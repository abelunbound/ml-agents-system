import dash
from dash import html, dcc
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/analytics', name='Analytics')

layout = dbc.Container([
    html.H2("Analytics Dashboard", className="mb-4 mt-3"),
    
    dbc.Alert(
        "Cross-project analytics will be available in Release 4",
        color="info"
    )
], fluid=True)
