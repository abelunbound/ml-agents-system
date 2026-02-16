import dash
from dash import Dash, html, dcc
import dash_bootstrap_components as dbc
from config.settings import settings

# Initialize Dash app with multi-page support
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    use_pages=True,
    suppress_callback_exceptions=True,
    pages_folder='pages'
)

server = app.server

# ============================================================================
# LAYOUT - Wrapper with navigation
# ============================================================================

app.layout = dbc.Container([
    # Navigation bar
    dbc.NavbarSimple(
        children=[
            dbc.NavItem(dbc.NavLink("Home", href="/")),
            dbc.NavItem(dbc.NavLink("Projects", href="/projects")),
            dbc.NavItem(dbc.NavLink("Analytics", href="/analytics")),
            dbc.NavItem(dbc.NavLink("Settings", href="/settings")),
        ],
        brand="ML Agent Orchestrator",
        brand_href="/",
        color="primary",
        dark=True,
        className="mb-3"
    ),
    
    # Page content will be rendered here
    dash.page_container,
    
    # Global stores (accessible across pages)
    dcc.Store(id='global-project-state', storage_type='session'),
    dcc.Store(id='global-user-settings', storage_type='local')
    
], fluid=True, className="px-4")


if __name__ == '__main__':
    app.run(debug=True, port=8050)
