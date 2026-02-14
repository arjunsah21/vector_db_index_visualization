from __future__ import annotations

import logging

import streamlit as st

from src.app_chunk_explorer import render_chunk_explorer_sidebar
from src.app_config import ensure_data_dir
from src.app_index_structure import render_index_structure
from src.app_search import render_search_panel
from src.app_sidebar import render_sidebar
from src.app_state import ensure_state, setup_logging


setup_logging()
logger = logging.getLogger(__name__)
logger.info("Starting Vector Index Visualization app")

ensure_data_dir()

st.set_page_config(page_title="Vector Index Visualization", layout="wide")
st.title("Vector Index Visualization")

ensure_state()

sidebar_config = render_sidebar()
render_search_panel(
    k=sidebar_config.k,
    index_type=sidebar_config.index_type,
    nprobe=sidebar_config.nprobe,
)
render_index_structure()
render_chunk_explorer_sidebar()
