from pathlib import Path

import streamlit as st


FRONTEND_DIR = Path(__file__).resolve().parents[1]
ASSET_DIR = FRONTEND_DIR / "assets"

_THEMES = {
    "light": {
        "background": "#F8FAFC",
        "surface": "#FFFFFF",
        "sidebar": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#64748B",
        "border": "#E2E8F0",
        "accent": "#4F46E5",
        "accent_soft": "#EEF2FF",
        "hover": "#F1F5F9",
        "on_accent": "#FFFFFF",
        "shadow": "0 1px 3px rgba(15, 23, 42, .06)",
    },
    "dark": {
        "background": "#0B1120",
        "surface": "#111B2E",
        "sidebar": "#0B1120",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "border": "#263449",
        "accent": "#818CF8",
        "accent_soft": "#202447",
        "hover": "#151F32",
        "on_accent": "#0B1120",
        "shadow": "0 2px 8px rgba(0, 0, 0, .18)",
    },
}


def initialize_theme() -> None:
    st.session_state.setdefault("light_mode", False)


def toggle_theme() -> None:
    st.session_state.light_mode = not st.session_state.light_mode


def is_dark() -> bool:
    return not bool(st.session_state.get("light_mode", False))


def logo_path() -> str:
    return str(ASSET_DIR / ("logo-dark.svg" if is_dark() else "logo-light.svg"))


def theme_palette() -> dict[str, str]:
    return _THEMES["dark" if is_dark() else "light"].copy()


def inject_theme_styles() -> None:
    colors = _THEMES["dark" if is_dark() else "light"]
    st.html(
        f"""
        <style>
        :root {{
          color-scheme: {"dark" if is_dark() else "light"};
          --ml-bg: {colors["background"]};
          --ml-surface: {colors["surface"]};
          --ml-sidebar: {colors["sidebar"]};
          --ml-text: {colors["text"]};
          --ml-muted: {colors["muted"]};
          --ml-border: {colors["border"]};
          --ml-accent: {colors["accent"]};
          --ml-accent-soft: {colors["accent_soft"]};
          --ml-hover: {colors["hover"]};
          --ml-on-accent: {colors["on_accent"]};
          --ml-shadow: {colors["shadow"]};
        }}
        body,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
          background: var(--ml-bg);
          color: var(--ml-text);
          font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        [data-testid="stSidebar"] {{
          background: var(--ml-sidebar);
          border-right: 1px solid var(--ml-border);
          transition: background-color .18s ease, border-color .18s ease;
        }}
        [data-testid="stSidebar"][data-collapsed="false"] {{
          width: 272px !important;
          min-width: 272px !important;
          max-width: 272px !important;
          flex: 0 0 272px !important;
        }}
        [data-testid="stSidebarHeader"] {{
          min-height: 4.5rem;
          padding: .8rem 1rem .5rem;
        }}
        [data-testid="stSidebarNav"] {{
          padding: .2rem .55rem .8rem;
        }}
        [data-testid="stNavSectionHeader"] {{
          margin-top: 1rem;
          padding: .45rem .7rem .25rem;
        }}
        [data-testid="stNavSectionHeader"] p {{
          color: var(--ml-muted) !important;
          font-size: 12px !important;
          font-weight: 650 !important;
          letter-spacing: .09em;
          line-height: 1.4;
          text-transform: uppercase;
        }}
        [data-testid="stSidebarNavLink"] {{
          min-height: 42px;
          margin: 3px 0;
          padding: .55rem .75rem;
          border-radius: 10px;
          color: var(--ml-text) !important;
          transition: background-color .16s ease, color .16s ease;
        }}
        [data-testid="stSidebarNavLink"]:hover {{
          background: var(--ml-hover);
          color: var(--ml-text) !important;
        }}
        [data-testid="stSidebarNavLink"] [data-testid="stMarkdownContainer"] p {{
          color: var(--ml-text) !important;
          font-size: 15px !important;
          font-weight: 500 !important;
          line-height: 1.45;
        }}
        [data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{
          color: var(--ml-muted) !important;
          font-size: 20px !important;
          line-height: 1;
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
          background: var(--ml-accent-soft);
          box-shadow: inset 2px 0 0 var(--ml-accent);
          color: var(--ml-text) !important;
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stMarkdownContainer"] p {{
          color: var(--ml-text) !important;
          font-weight: 600 !important;
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{
          color: var(--ml-accent) !important;
        }}
        [data-testid="stIconMaterial"] {{
          color: var(--ml-text) !important;
          font-size: 19px !important;
        }}
        [data-testid="stHeadingIcon"] {{
          color: var(--ml-accent) !important;
          font-size: 19px !important;
        }}
        .st-key-page-heading {{
          margin-bottom: 1.5rem;
        }}
        .st-key-page-heading h1 {{
          color: var(--ml-text);
          font-size: 30px !important;
          font-weight: 700 !important;
          letter-spacing: -.035em;
          line-height: 1.2;
          margin-bottom: .35rem;
        }}
        .st-key-page-heading [data-testid="stIconMaterial"] {{
          color: var(--ml-accent) !important;
          font-size: 28px !important;
        }}
        .st-key-page-heading [data-testid="stHeadingIcon"] {{
          color: var(--ml-accent) !important;
          font-size: 28px !important;
        }}
        [data-testid="stHeading"] h2,
        [data-testid="stMarkdownContainer"] h2 {{
          color: var(--ml-text);
          font-size: 21px;
          font-weight: 650;
          letter-spacing: -.02em;
        }}
        [data-testid="stHeading"] h3,
        [data-testid="stMarkdownContainer"] h3 {{
          color: var(--ml-text);
          font-size: 19px;
          font-weight: 600;
          letter-spacing: -.015em;
        }}
        [data-testid="stCaptionContainer"] {{
          color: var(--ml-muted);
          font-size: 13px;
        }}
        [data-testid="stMetric"] {{
          background: var(--ml-surface);
          border: 1px solid var(--ml-border);
          border-radius: 14px;
          box-shadow: var(--ml-shadow);
        }}
        [data-testid="stMetricLabel"] p {{
          color: var(--ml-muted);
          font-size: 13px;
          font-weight: 500;
        }}
        [data-testid="stMetricValue"] {{
          color: var(--ml-text);
          font-weight: 650;
        }}
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {{
          background: var(--ml-surface);
          border: 1px solid var(--ml-border);
          border-radius: 12px;
          overflow: hidden;
        }}
        [data-testid="stAlertContainer"] {{
          background: var(--ml-surface) !important;
          border: 1px solid var(--ml-border) !important;
          border-radius: 12px;
          color: var(--ml-text) !important;
        }}
        [data-testid="stAlertContainer"] p {{
          color: var(--ml-text) !important;
        }}
        [data-testid="stAlertContainer"] [data-testid="stIconMaterial"],
        [data-testid="stAlertContainer"] svg {{
          color: var(--ml-accent) !important;
          fill: currentColor;
        }}
        [data-testid="stFileUploader"] section {{
          background: var(--ml-surface);
          border: 1px dashed var(--ml-border);
          border-radius: 14px;
        }}
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-tertiary"] {{
          border-radius: 10px;
          font-weight: 550;
          transition: background-color .16s ease, border-color .16s ease, color .16s ease;
        }}
        [data-testid="stBaseButton-primary"] {{
          color: var(--ml-on-accent) !important;
        }}
        [data-testid="stBaseButton-primary"] p,
        [data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"],
        [data-testid="stBaseButton-primary"] svg {{
          color: var(--ml-on-accent) !important;
          fill: currentColor;
        }}
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-tertiary"] {{
          color: var(--ml-text);
        }}
        [data-testid="stBaseButton-secondary"] {{
          background: var(--ml-surface) !important;
          border: 1px solid var(--ml-border) !important;
          color: var(--ml-text) !important;
        }}
        [data-testid="stBaseButton-secondary"]:hover {{
          background: var(--ml-hover) !important;
          border-color: var(--ml-accent) !important;
        }}
        [data-testid="stBaseButton-secondary"] svg,
        [data-testid="stBaseButton-tertiary"] svg {{
          color: currentColor;
        }}
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stMultiSelect"] [role="combobox"] {{
          background: var(--ml-surface) !important;
          border: 1px solid var(--ml-border) !important;
          color: var(--ml-text) !important;
          border-radius: 10px;
        }}
        [data-testid="stSelectbox"] input,
        [data-testid="stMultiSelect"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea {{
          color: var(--ml-text) !important;
        }}
        [role="listbox"] {{
          background: var(--ml-surface) !important;
          border: 1px solid var(--ml-border);
        }}
        [role="option"] {{
          color: var(--ml-text) !important;
        }}
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] label,
        [data-testid="stRadio"] label {{
          color: var(--ml-text) !important;
        }}
        [data-testid="stPageLink-NavLink"] {{
          color: var(--ml-accent) !important;
          font-size: 15px;
          font-weight: 550;
          text-decoration: none !important;
        }}
        [data-testid="stPageLink-NavLink"] p,
        [data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {{
          color: var(--ml-accent) !important;
        }}
        [data-testid="stPageLink-NavLink"]:hover {{
          color: var(--ml-text) !important;
          text-decoration: underline !important;
          text-underline-offset: 3px;
        }}
        .st-key-topbar {{
          align-items: center;
          border-bottom: 1px solid var(--ml-border);
          margin-bottom: 1.4rem;
          padding: .15rem 0 .85rem;
        }}
        .st-key-topbar [data-testid="stCaptionContainer"] {{
          color: var(--ml-muted);
          font-size: 14px;
          font-weight: 550;
        }}
        .st-key-topbar [data-testid="stBaseButton-tertiary"] {{
          background: var(--ml-surface);
          border: 1px solid var(--ml-border);
          color: var(--ml-text) !important;
        }}
        .st-key-topbar [data-testid="stBaseButton-tertiary"] p,
        .st-key-topbar [data-testid="stBaseButton-tertiary"] [data-testid="stIconMaterial"],
        .st-key-topbar [data-testid="stBaseButton-tertiary"] svg {{
          color: var(--ml-text) !important;
          fill: currentColor;
        }}
        .st-key-topbar [data-testid="stPageLink-NavLink"] {{
          border-radius: 10px;
          color: var(--ml-text);
          font-size: 14px;
        }}
        .st-key-topbar [data-testid="stPageLink-NavLink"],
        .st-key-topbar [data-testid="stPageLink-NavLink"] p,
        .st-key-topbar [data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {{
          color: var(--ml-text) !important;
        }}
        .ml-empty {{
          border: 1px dashed var(--ml-border);
          background: var(--ml-surface);
          border-radius: 14px;
          padding: 2rem;
          text-align: center;
        }}
        *:focus-visible {{
          outline: 2px solid var(--ml-accent);
          outline-offset: 2px;
        }}
        @media (max-width: 760px) {{
          [data-testid="stSidebar"][data-collapsed="false"] {{
            width: min(272px, 85vw) !important;
            min-width: min(272px, 85vw) !important;
            max-width: min(272px, 85vw) !important;
            flex-basis: min(272px, 85vw) !important;
          }}
          .st-key-page-heading h1 {{ font-size: 28px !important; }}
          .st-key-topbar {{ margin-bottom: 1rem; }}
          .st-key-topbar [data-testid="stPageLink-NavLink"] p,
          .st-key-topbar [data-testid="stBaseButton-tertiary"] p {{
            font-size: 0 !important;
          }}
          .st-key-topbar [data-testid="stPageLink-NavLink"],
          .st-key-topbar [data-testid="stBaseButton-tertiary"] {{
            min-width: 40px;
            padding-left: .5rem;
            padding-right: .5rem;
          }}
          .st-key-topbar [data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"],
          .st-key-topbar [data-testid="stBaseButton-tertiary"] [data-testid="stIconMaterial"] {{
            font-size: 20px !important;
          }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          *, *::before, *::after {{ transition-duration: .01ms !important; }}
        }}
        </style>
        """
    )
