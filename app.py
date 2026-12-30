"""G AI Agent in the browser (ARIVITHAI Technologies).

    venv\\Scripts\\python.exe -m streamlit run app.py      then open http://localhost:8501

This file only sets up the window and the menu. Pages are in views/, shared code
is in ui_common.py, and G itself is in the other modules.
"""

import streamlit as st

import ui_common as ui

# Title and icon of the browser tab; "wide" suits the tables.
st.set_page_config(page_title=ui.APP_NAME, page_icon=str(ui.ASSETS / "mark.svg"), layout="wide")
ui.apply_style()      # a few CSS rules
ui.draw_logo()        # brand above the menu
ui.start_state()      # the values this tab remembers between clicks

# (file, title, icon). st.Page describes a page; st.navigation draws the menu.
PAGES = [("chat", "AI Chat", "chat"), ("memory", "Memory Management", "psychology"),
         ("tools", "Available Tools", "handyman"), ("dataset", "Training Dataset", "dataset"),
         ("feedback", "Feedback Management", "rate_review"),
         ("training", "Model Training", "model_training"),
         ("performance", "Model Performance", "monitoring"), ("settings", "Settings", "settings")]
page = st.navigation([
    st.Page(f"views/{name}_page.py", title=title, icon=f":material/{icon}:", url_path=name,
            default=name == "chat")
    for name, title, icon in PAGES])
page.run()            # runs the chosen page's script
ui.sidebar_footer()   # active model and brand
