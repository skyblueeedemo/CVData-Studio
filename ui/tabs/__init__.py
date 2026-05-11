# CVData-Studio Tab Modules
# Each module creates one tab of the Gradio UI

from ui.tabs.home import create_home_tab
from ui.tabs.data_manage import create_data_manage_tab
from ui.tabs.data_analysis import create_data_analysis_tab
from ui.tabs.ai_labeling import create_ai_labeling_tab
from ui.tabs.data_augment import create_data_augment_tab
from ui.tabs.label_extract import create_label_extract_tab
from ui.tabs.json_convert import create_json_convert_tab
from ui.tabs.other import create_other_tab

__all__ = [
    "create_home_tab",
    "create_data_manage_tab",
    "create_data_analysis_tab",
    "create_ai_labeling_tab",
    "create_data_augment_tab",
    "create_label_extract_tab",
    "create_json_convert_tab",
    "create_other_tab",
]
