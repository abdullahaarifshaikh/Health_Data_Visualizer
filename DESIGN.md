# HealthLens design language

HealthLens is a calm workspace for exploring health datasets. Keep the interface readable and let the current task determine what is most prominent.

## Foundations

- Use the existing colors in `static/style.css`: paper `#f8faf7`, ink `#203e3a`, muted `#778783`, green `#176b59`, border `#e1e8e4`, and soft tint `#edf4ed`. Use ink for readable text and reserve green for primary actions and emphasis. Check contrast when adding new text styles.
- Use the existing DM Sans font stack and system fallback. Distinguish headings, body text, and supporting text with size and weight.
- Keep spacing and alignment consistent. Style controls within their own component so a sidebar rule cannot change a main-panel layout.

## Workspace

- Keep the collapsible sidebar for navigation, chat history, and dataset controls. The empty chat must also offer both ways to begin so its actions remain usable when the sidebar is closed.
- In the empty chat, pair **Explore sample data** and **Upload dataset**. Give both the same width, height, typography, and alignment. Keep the sample action filled and the upload action outlined. Place them side by side when they fit and stack them at the same width when space is tight.
- Keep labels short and literal. Use the same action name wherever the user can perform the same task.
- Keep charts, dataset details, and conversation content easy to scan. Preserve keyboard focus indicators and provide clear loading, empty, and error states.

## Review before release

Check the actual interface on a wide and narrow screen. For empty-chat changes, check the layout after a refresh and after choosing **New chat**, and check it with the sidebar collapsed. Verify affected controls with keyboard and pointer input. Judge the rendered sizes and alignment as well as whether the build passes.
