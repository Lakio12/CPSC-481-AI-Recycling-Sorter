# Window dimensions
# =================================================

WINDOW_SIZE = "900x550"
MIN_WINDOW_WIDTH = 700
MIN_WINDOW_HEIGHT = 650

# Colors
# =================================================

BACKGROUND = "#F1F5F1"
PRIMARY_GREEN = "#287447"
DARK_GREEN = "#204D35"
PANEL_BACKGROUND = "#FFFFFF"
SECONDARY_BUTTON = "#E5EDE6"
TEXT_COLOR = "#222222"
SECONDARY_TEXT = "#59675E"
BORDER_COLOR = "#B8C9BC"
PREVIEW_BACKGROUND = "#E5EDE6"

# Active button colors
ACTIVE_GREEN = "#1E5C38"
ACTIVE_SECONDARY = "#CCDCCE"

# Fonts
# =================================================

TITLE_FONT = ("Arial", 24, "bold")
SUBTITLE_FONT = ("Arial", 11)
BODY_FONT = ("Arial", 12)
BUTTON_FONT = ("Arial", 11)
HEADING_FONT = ("Arial", 12, "bold")
STATUS_FONT = ("Arial", 10)
PREVIEW_FONT = ("Arial", 14)

# Application title
# =================================================

TITLE_STYLE = {
    "font": TITLE_FONT,
    "bg": BACKGROUND,
    "fg": DARK_GREEN
}

SUBTITLE_STYLE = {
    "font": SUBTITLE_FONT,
    "bg": BACKGROUND,
    "fg": SECONDARY_TEXT
}

# Regular button styling
# =================================================

BUTTON_STYLE = {
    "font": BUTTON_FONT,
    "bg": SECONDARY_BUTTON,
    "fg": DARK_GREEN,
    "activebackground": ACTIVE_SECONDARY,
    "activeforeground": DARK_GREEN,
    "padx": 12,
    "pady": 6,
    "relief": "raised",
    "borderwidth": 2,
    "cursor": "hand2"
}

# Classify button styling
# =================================================

CLASSIFY_BUTTON_STYLE = {
    "font": ("Arial", 11, "bold"),
    "bg": PRIMARY_GREEN,
    "fg": "white",
    "activebackground": ACTIVE_GREEN,
    "activeforeground": "white",
    "padx": 12,
    "pady": 6,
    "relief": "raised",
    "borderwidth": 2,
    "cursor": "hand2"
}

# Image preview styling
# =================================================

PREVIEW_STYLE = {
    "width": 400,
    "height": 250,
    "bg": PREVIEW_BACKGROUND,
    "highlightbackground": BORDER_COLOR,
    "highlightthickness": 2
}

IMAGE_LABEL_STYLE = {
    "bg": PREVIEW_BACKGROUND,
    "fg": SECONDARY_TEXT,
    "font": PREVIEW_FONT
}

# Classification results styling
# =================================================

RESULTS_FRAME_STYLE = {
    "bg": PANEL_BACKGROUND,
    "padx": 15,
    "pady": 12,
    "highlightbackground": BORDER_COLOR,
    "highlightthickness": 1,
    "relief": "flat"
}

RESULTS_HEADING_STYLE = {
    "font": HEADING_FONT,
    "bg": PANEL_BACKGROUND,
    "fg": DARK_GREEN
}

RESULT_LABEL_STYLE = {
    "font": BODY_FONT,
    "bg": PANEL_BACKGROUND,
    "fg": TEXT_COLOR
}

GUIDANCE_STYLE = {
    "font": SUBTITLE_FONT,
    "bg": PANEL_BACKGROUND,
    "fg": TEXT_COLOR
}

# Status message styling
# =================================================

STATUS_STYLE = {
    "font": STATUS_FONT,
    "bg": BACKGROUND,
    "fg": SECONDARY_TEXT
}