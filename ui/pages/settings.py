import dash
from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/settings', name='Settings')

layout = dbc.Container([
    html.H2("Settings", className="mb-4 mt-3"),
    
    dbc.Card([
        dbc.CardHeader("Configuration"),
        dbc.CardBody([
            dbc.Label("Default Budget ($)"),
            dbc.Input(id="budget-input", type="number", value=50, className="mb-3"),
            
            dbc.Label("Default Model Type"),
            dbc.Select(
                id="model-type-select",
                options=[
                    {"label": "XGBoost", "value": "xgboost"},
                    {"label": "Random Forest", "value": "rf"},
                    {"label": "Neural Network", "value": "nn"}
                ],
                value="xgboost",
                className="mb-3"
            ),
            
            dbc.Button("Save Settings", color="primary")
        ])
    ])
], fluid=True)
