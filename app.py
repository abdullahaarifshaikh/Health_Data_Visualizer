import hashlib
import io
import re
import os
import secrets
import threading
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, session, stream_with_context
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()
os.environ.setdefault('SCARF_NO_ANALYTICS', 'true')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(Path(__file__).parent / '.cache' / 'tiktoken'))
from core.workflow import graph, profile_frame
from core.education import build_graph
from core.tools import ToolContext
from core.storage import Workspace, session_secret
DEFAULT_GRAPH = graph

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.secret_key = session_secret()
app.config.update(MAX_CONTENT_LENGTH=10 * 1024 * 1024, SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE='Strict', SESSION_COOKIE_SECURE=bool(os.getenv('APP_PROXY_SECRET')))
datasets = {}
workspaces = {}
store_lock = threading.Lock()
runs = {}
pending_stops = {}
login_limits = {}
auth_lock = threading.Lock()


@app.before_request
def local_requests():
    if request.path.startswith('/api/') and request.path not in ('/api/account', '/api/status'):
        if not session.get('login_id'):
            return jsonify(error='Sign in to continue.'), 401
    proxy_secret = os.getenv('APP_PROXY_SECRET')
    if proxy_secret:
        supplied = request.headers.get('X-HealthLens-Proxy', '')
        if not secrets.compare_digest(supplied, proxy_secret):
            return jsonify(error='Use the HealthLens website to access this service.'), 403
        return None
    if request.host.split(':')[0] not in ('127.0.0.1', 'localhost'):
        return jsonify(error='Use localhost to open this app.'), 403
    if request.method == 'POST':
        origin = request.headers.get('Origin')
        if origin and origin != request.host_url.rstrip('/'):
            return jsonify(error='Cross-origin requests are not allowed.'), 403


def owner():
    return session['owner']


def workspace_for(key, require_existing=False):
    with store_lock:
        if key not in workspaces:
            workspaces[key] = Workspace(key, require_existing=require_existing)
        return workspaces[key]


def workspace():
    return workspace_for(owner())


def sign_in(login_id, account_id):
    session.clear()
    session.update(login_id=login_id, owner=account_id)
    session.permanent = True


@app.route('/api/account', methods=['GET', 'POST'])
def account():
    if request.method == 'GET':
        return jsonify(login_id=session.get('login_id'))
    body = request.get_json(silent=True) or {}
    action = body.get('action')
    if action == 'logout':
        session.clear()
        return jsonify(ok=True)
    login_id, password = body.get('login_id'), body.get('password')
    login_id = login_id.strip().lower() if isinstance(login_id, str) else ''
    valid_id = re.fullmatch(r'[a-z0-9_.-]{3,40}', login_id) or (
        len(login_id) <= 254 and re.fullmatch(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+", login_id))
    if (action not in ('register', 'login') or not valid_id
            or not isinstance(password, str) or not 1 <= len(password) <= 128):
        return jsonify(error='Enter a username or email and a password. Usernames must have 3 to 40 letters, numbers, dots, hyphens, or underscores.'), 400
    if action == 'register' and len(password) < 12:
        return jsonify(error='Use at least 12 characters for your password.'), 400

    # Preserve the same account identifier if another sign-in provider is linked later.
    account_id = 'account_' + hashlib.sha256(login_id.encode()).hexdigest()
    with auth_lock:
        now = time.monotonic()
        for key in list(login_limits):
            if login_limits[key][0] <= now:
                del login_limits[key]
        client = request.headers.get('X-HealthLens-Client') if os.getenv('APP_PROXY_SECRET') else request.remote_addr
        key = client or 'unknown'
        expiry, attempts = login_limits.get(key, (now + 60, 0))
        if attempts >= 20:
            return jsonify(error='Too many attempts. Try again in a minute.'), 429
        login_limits[key] = expiry, attempts + 1
        try:
            repository = workspace_for(account_id, require_existing=action == 'login')
        except FileNotFoundError:
            return jsonify(error='Incorrect login ID or password.'), 401
        with repository.lock:
            repository.conn.execute('CREATE TABLE IF NOT EXISTS credentials (password_hash TEXT NOT NULL)')
            saved = repository.conn.execute('SELECT password_hash FROM credentials').fetchone()
            if action == 'register':
                if saved:
                    return jsonify(error='That login ID is taken.'), 409
                guest = session.get('owner')
                if not session.get('login_id') and guest and not guest.startswith('account_'):
                    source = workspace_for(guest)
                    with source.lock:
                        source.conn.backup(repository.conn)
                    repository.conn.execute('CREATE TABLE IF NOT EXISTS credentials (password_hash TEXT NOT NULL)')
                repository.conn.execute('INSERT INTO credentials VALUES (?)', (generate_password_hash(password),))
                repository.conn.commit()
                try:
                    repository.backup()
                except Exception:
                    repository.conn.execute('DELETE FROM credentials')
                    repository.conn.commit()
                    raise
            elif not saved or not check_password_hash(saved[0], password):
                return jsonify(error='Incorrect login ID or password.'), 401
    sign_in(login_id, account_id)
    return jsonify(login_id=login_id)


def chat_list():
    repository = workspace()
    with repository.lock:
        rows = repository.conn.execute("""
            SELECT datasets.id, chat.key,
                COALESCE(substr(json_extract(chat.value, '$.responses[0].question'), 1, 70),
                         json_extract(datasets.payload, '$.name'))
            FROM datasets, json_each(datasets.payload, '$.chats') AS chat
            ORDER BY datasets.rowid DESC, chat.id DESC
        """).fetchall()
    return [{'id': chat_id, 'dataset_id': dataset_id, 'title': title}
            for dataset_id, chat_id, title in rows]


def view_dataset(data=None):
    return {**(dataset_payload(data) if data else {}), 'chats': chat_list()}


def persist(data):
    # Save app history and native LangGraph checkpoints in the same workspace DB.
    data['chats'][data['active_chat']] = {k: data.get(k) for k in ('responses', 'history', 'turns', 'checkpoint')}
    repository = workspace()
    repository.save_dataset(session['dataset'], data)
    repository.backup()


def get_dataset():
    key = session.get('dataset')
    if not key:
        return None
    repository = workspace()
    with store_lock:
        data = datasets.get(key)
        if data is None:
            data = repository.load_dataset(key)
            if data:
                data.update(updated=time.time(), lock=threading.Lock())
                datasets[key] = data
        if data and data['owner'] == owner():
            data['updated'] = time.time()
            return data
    return None


def save_dataset(frame, name):
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty:
        raise ValueError('The file has no data rows.')
    if frame.columns.duplicated().any():
        raise ValueError('Column names must be unique after trimming spaces.')
    if len(frame) > 100000 or len(frame.columns) > 150:
        raise ValueError('Use up to 100,000 rows and 150 columns.')
    token = secrets.token_urlsafe(24)
    with store_lock:
        if len(datasets) >= 8:
            idle = [key for key, value in datasets.items() if not value['lock'].locked()]
            if idle:
                del datasets[min(idle, key=lambda key: datasets[key]['updated'])]
        datasets[token] = {'frame': frame, 'name': name, 'history': [], 'turns': [], 'responses': [], 'owner': owner(),
                           'updated': time.time(), 'lock': threading.Lock()}
    session['dataset'] = token
    dataset_payload(datasets[token])
    session['chat'] = datasets[token]['active_chat']
    persist(datasets[token])
    return view_dataset(datasets[token])


def activate_chat(data, chat_id):
    if chat_id in data['chats'] and chat_id != data['active_chat']:
        data['active_chat'] = chat_id
        data.update(data['chats'][chat_id])


def dataset_payload(data):
    import json
    frame = data['frame']
    numeric = [str(c) for c in frame.select_dtypes(include='number').columns if not str(c).lower().endswith('_id')]
    suggestions = ['Help me understand this dataset.', 'What do the missing values mean for this analysis?']
    if numeric:
        pair = ['heart_rate_bpm', 'sleep_hours'] if all(c in numeric for c in ['heart_rate_bpm', 'sleep_hours']) else numeric[:2]
        if len(pair) == 2:
            suggestions.insert(0, f'How are {pair[0].replace("_", " ")} and {pair[1].replace("_", " ")} related?')
        suggestions.append(f'Explain the distribution of {numeric[0]}.')
    chats = data.setdefault('chats', {})
    active = data.setdefault('active_chat', secrets.token_urlsafe(12))
    chats[active] = {k: data.get(k) for k in ('responses', 'history', 'turns', 'checkpoint')}
    return {'name': data['name'], 'profile': profile_frame(frame),
            'preview': json.loads(frame.head(12).to_json(orient='values', date_format='iso')),
            'columns': list(frame.columns), 'suggestions': suggestions, 'conversation': data['responses'],
            'active_chat': active, 'chats': [{'id': key, 'title': value['responses'][0]['question'][:70] if value['responses'] else 'New chat'} for key, value in reversed(list(chats.items()))]}


@app.post('/api/chats')
def manage_chats():
    body = request.get_json(silent=True) or {}
    action = body.get('action')
    if action == 'new':
        session.pop('dataset', None)
        session.pop('chat', None)
        return jsonify(view_dataset())
    previous = session.get('dataset')
    if action == 'select':
        dataset_id = body.get('dataset_id')
        if not isinstance(dataset_id, str):
            return jsonify(error='Chat not found.'), 404
        session['dataset'] = dataset_id
    data = get_dataset()
    if action == 'select':
        if previous:
            session['dataset'] = previous
        else:
            session.pop('dataset', None)
    if not data:
        return jsonify(error='Upload a dataset first.'), 400
    if not data['lock'].acquire(blocking=False):
        return jsonify(error='Wait for the current answer before changing chats.'), 409
    try:
        dataset_payload(data)
        if action == 'select':
            key = body.get('id')
            if not isinstance(key, str) or key not in data['chats']:
                return jsonify(error='Chat not found.'), 404
            session['dataset'] = dataset_id
            session['chat'] = key
            activate_chat(data, key)
        elif action == 'clear':
            activate_chat(data, session.get('chat'))
            workspace().clear_chat(session['dataset'], data['active_chat'])
            data.update(responses=[], history=[], turns=[], checkpoint=None)
        else:
            return jsonify(error='Unknown chat action.'), 400
        persist(data)
        return jsonify(view_dataset(data))
    finally:
        data['lock'].release()


@app.get('/')
def index():
    return app.send_static_file('index.html')


@app.get('/api/status')
def status():
    import importlib.util
    from core.models import model_name, provider_name, configured
    return jsonify(model=model_name(), provider=provider_name(), configured=configured(),
                   engine=os.getenv('ANALYSIS_BACKEND', 'education'),
                   workflow_version='planned-composable-v2', memory_backend='sqlite+private_blob' if os.getenv('HEALTHLENS_STORAGE_URL') else 'sqlite',
                   pandasai_installed=importlib.util.find_spec('pandasai') is not None)


@app.get('/api/dataset')
def current_dataset():
    data = get_dataset()
    if not data:
        return jsonify(view_dataset())
    with data['lock']:
        activate_chat(data, session.get('chat'))
        return jsonify(view_dataset(data))


@app.post('/api/upload')
def upload():
    file = request.files.get('file')
    if not file or not file.filename:
        return jsonify(error='Choose a CSV or Excel file.'), 400
    suffix = Path(file.filename).suffix.lower()
    try:
        if suffix == '.csv':
            frame = pd.read_csv(file, nrows=100001)
        elif suffix == '.xlsx':
            import zipfile
            raw = file.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 100 * 1024 * 1024:
                    raise ValueError('This workbook expands beyond the supported size.')
            frame = pd.read_excel(io.BytesIO(raw), nrows=100001)
        else:
            return jsonify(error='Supported files: .csv and .xlsx. Excel loads the first worksheet.'), 400
        return jsonify(save_dataset(frame, Path(file.filename).name))
    except ValueError as exc:
        return jsonify(error=str(exc)[:250]), 400
    except Exception:
        return jsonify(error='Unable to read this file. Check its format and headers.'), 400


@app.post('/api/sample')
def sample():
    sample_path = Path(__file__).parent / 'data' / 'health_lens_test_dataset.csv'
    frame = pd.read_csv(sample_path)
    return jsonify(save_dataset(frame, 'Synthetic health tracking sample'))


@app.post('/api/cancel')
def cancel():
    body = request.get_json(silent=True) or {}
    run_id = body.get('run_id')
    if isinstance(run_id, str) and re.fullmatch(r'[a-zA-Z0-9-]{1,64}', run_id):
        with store_lock:
            event = runs.get((owner(), run_id))
            if event is not None:
                event.set()
            else:
                now = time.monotonic()
                for key in list(pending_stops):
                    if pending_stops[key] < now:
                        del pending_stops[key]
                if len(pending_stops) < 1000:
                    pending_stops[(owner(), run_id)] = now + 120
    return jsonify(ok=True)


@app.post('/api/chat')
def chat():
    data = get_dataset()
    if not data:
        return jsonify(error='Upload a dataset first.'), 400
    body = request.get_json(silent=True) or {}
    question = body.get('question', '')
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        return jsonify(error='Enter a question between 1 and 4,000 characters.'), 400
    if not data['lock'].acquire(blocking=False):
        return jsonify(error='An analysis is already running for this dataset.'), 409
    activate_chat(data, session.get('chat'))
    repository = workspace()
    use_checkpoints = graph is DEFAULT_GRAPH and os.getenv('ANALYSIS_BACKEND', 'education') != 'pandasai'
    active_graph = build_graph(checkpointer=repository.checkpointer) if use_checkpoints else graph
    previous = [] if use_checkpoints else [message for turn in data['turns'] for message in turn]
    inputs = {'question': question, 'dataset_id': session['dataset']}
    if not use_checkpoints:
        inputs.update(frame=data['frame'], history=data['history'], messages=previous)
    context = ToolContext(data['frame'], repository, session['dataset'], data['active_chat'])
    config = {'configurable': {'thread_id': session['dataset'] + ':' + data['active_chat']}, 'recursion_limit': 24}

    def remember(state):
        if use_checkpoints:
            latest = active_graph.get_state({'configurable': {'thread_id': config['configurable']['thread_id']}})
            data['checkpoint'] = latest.config['configurable'].get('checkpoint_id')
        result = state['result']
        data['responses'] = data['responses'] + [{'question': question, 'result': result, 'trace': state.get('trace', [])}]
        data['history'] = data['history'] + [{'question': question, 'answer': result.get('answer', '')}]
        if state.get('messages') and not use_checkpoints:
            data['turns'] = data['turns'] + [state['messages'][len(previous):]]
        persist(data)

    if use_checkpoints and data['responses'] and not data.get('checkpoint'):
        latest = active_graph.get_state(config)
        data['checkpoint'] = latest.config['configurable'].get('checkpoint_id')
        if data['checkpoint']:
            persist(data)
    if data.get('checkpoint') and use_checkpoints:
        config['configurable']['checkpoint_id'] = data['checkpoint']

    if request.headers.get('Accept') == 'application/x-ndjson':
        run_id = body.get('run_id')
        if not isinstance(run_id, str) or not re.fullmatch(r'[a-zA-Z0-9-]{1,64}', run_id):
            run_id = secrets.token_hex(16)
        run_key = (owner(), run_id)
        stopped = threading.Event()
        with store_lock:
            if run_key in runs:
                data['lock'].release()
                return jsonify(error='This request is already running.'), 409
            runs[run_key] = stopped
            if pending_stops.pop(run_key, 0) > time.monotonic():
                stopped.set()
        import json
        labels = {'understand_question': 'Understanding your question', 'plan_analysis': 'Planning the analysis', 'check_completion': 'Checking that requested work is complete', 'prepare_answer': 'Preparing your answer from the evidence', 'reply_social': 'Replying', 'tutor': 'Choosing the next step', 'tools': 'Calculating or drawing your chart', 'plan_response': 'Checking the data',
                  'calculate_evidence': 'Explaining what the evidence means', 'explain_findings': 'Preparing your answer',
                  'verify_explanation': 'Checking the explanation against the calculations', 'respond': 'Putting your lesson together'}

        @stream_with_context
        def events():
            committed = False
            try:
                yield json.dumps({'type': 'progress', 'message': 'Reading your question'}) + '\n'
                if stopped.is_set():
                    yield json.dumps({'type': 'stopped'}) + '\n'
                    return
                last_step = None
                state = None
                for state in active_graph.stream(inputs, config=config, context=context, stream_mode='values'):
                    if stopped.is_set():
                        break
                    trace = state.get('trace', [])
                    step = trace[-1] if trace else None
                    if step and step != last_step:
                        yield json.dumps({'type': 'progress', 'message': labels.get(step, 'Working through your question')}) + '\n'
                        last_step = step
                with store_lock:
                    runs.pop(run_key, None)
                if stopped.is_set():
                    yield json.dumps({'type': 'stopped'}) + '\n'
                elif state is None or state.get('error'):
                    yield json.dumps({'type': 'error', 'error': state.get('error') if state else 'Unable to start the tutor.'}) + '\n'
                else:
                    remember(state)
                    committed = True
                    yield json.dumps({'type': 'result', 'result': state['result'], 'trace': state['trace']}, allow_nan=False) + '\n'
            except Exception as exc:
                from core.errors import describe_failure
                yield json.dumps({'type': 'error', 'error': describe_failure(exc)}) + '\n'
            finally:
                with store_lock:
                    runs.pop(run_key, None)
                if not committed and use_checkpoints and not data.get('checkpoint') and not data['responses']:
                    try:
                        repository.clear_chat(session['dataset'], data['active_chat'])
                    finally:
                        data['lock'].release()
                else:
                    data['lock'].release()
        return Response(events(), content_type='application/x-ndjson', headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    try:
        state = active_graph.invoke(inputs, config=config, context=context)
        if state.get('error'):
            return jsonify(error=state['error'], trace=state['trace']), 422
        result = state['result']
        remember(state)
        return jsonify(result=result, trace=state['trace'])
    finally:
        data['lock'].release()


@app.post('/api/clear')
def clear():
    data = get_dataset()
    if data:
        if not data['lock'].acquire(blocking=False):
            return jsonify(error='Wait for the current answer before removing the dataset.'), 409
        try:
            workspace().delete_dataset(session['dataset'], data['chats'])
            workspace().backup()
        finally:
            data['lock'].release()
    with store_lock:
        datasets.pop(session.get('dataset'), None)
    session.pop('dataset', None)
    session.pop('chat', None)
    return jsonify(ok=True)


@app.errorhandler(Exception)
def handle_error(exc):
    if isinstance(exc, HTTPException):
        return jsonify(error='File exceeds the 10 MB limit.' if exc.code == 413 else exc.description), exc.code
    app.logger.warning('Request failed: %s', type(exc).__name__)
    return jsonify(error='Unable to complete the request. Please try again.'), 500


if __name__ == '__main__':
    app.run(host=os.getenv('HOST', '127.0.0.1'), port=int(os.getenv('PORT', '5000')), debug=False)
