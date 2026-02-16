import dash
from dash import html, dcc, callback, Input, Output
import dash_bootstrap_components as dbc
from datetime import datetime

dash.register_page(__name__, path='/projects', name='Projects')

layout = dbc.Container([
    html.H2("Project Management", className="mb-4 mt-3"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Recent Projects"),
                dbc.CardBody([
                    dbc.ListGroup([
                        dbc.ListGroupItem([
                            html.Div([
                                html.Strong("Demo Project"),
                                html.Br(),
                                html.Small("Created: 2024-01-15", className="text-muted")
                            ])
                        ])
                    ])
                ])
            ])
        ], width=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Quick Actions"),
                dbc.CardBody([
                    dbc.Button("New Project", color="primary", className="me-2"),
                    dbc.Button("Import Project", color="secondary"),
                ])
            ])
        ], width=6)
    ])
], fluid=True)
