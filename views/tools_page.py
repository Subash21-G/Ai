"""Available Tools: what G can do, plus file upload and CSV analysis."""

import streamlit as st

import ui_common as ui
from tools import ToolError

st.title("Available Tools")
tools = ui.get_tools()
tab_files, tab_tools = st.tabs(["Files and CSV analysis", "Tool list"])

with tab_files, ui.guard("Files"):
    upload = st.file_uploader("Upload a TXT or CSV file (up to 2 MB)", type=["txt", "csv"],
                              max_upload_size=2)
    replace = st.checkbox("Replace a file that has the same name")
    if upload and st.button("Save file", type="primary"):
        try:
            st.success(f"Saved {tools.save_upload(upload.name, upload.getvalue(), replace)}")
        except ToolError as error:
            st.error(str(error))
    names = tools.list_files()
    name = st.selectbox("Open a file", names, index=None, placeholder="Choose a file")
    if name:
        ui.show_file(tools, name, f"file-{name}", detailed=True)

with tab_tools:
    for name, tool in tools.registry.items():     # the same registry the agent uses
        with st.expander(ui.TOOL_NAMES.get(name, name)):
            st.write(tool.description)
            st.caption("Type in the chat, for example:")
            st.code("\n".join(tool.examples), language=None)
