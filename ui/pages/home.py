import dash
from dash import html, dcc, Input, Output, State, callback, ctx
import dash_bootstrap_components as dbc
from pathlib import Path
import json
from datetime import datetime
import pandas as pd
import base64

from agents.data_engineer import DataEngineerAgent
from config.settings import settings

# Register page
dash.register_page(__name__, path='/', name='Home')

# ============================================================================
# PAGE LAYOUT
# ============================================================================

layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H2("Welcome to ML Agent Orchestrator", className="text-primary"),
            html.P("Upload your data and let AI agents handle the rest", className="text-muted")
        ])
    ], className="mb-3 mt-3"),
    
    dbc.Row([
        # Left panel - Chat Interface
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("💬 Chat Interface")),
                dbc.CardBody([
                    # Chat messages container
                    html.Div(
                        id="chat-messages",
                        style={
                            "height": "500px",
                            "overflowY": "scroll",
                            "border": "1px solid #ddd",
                            "padding": "10px",
                            "marginBottom": "10px",
                            "borderRadius": "5px"
                        }
                    ),
                    
                    # File upload
                    dcc.Upload(
                        id='upload-data',
                        children=html.Div([
                            '📎 Drag and Drop or ',
                            html.A('Select CSV File')
                        ]),
                        style={
                            'width': '100%',
                            'height': '60px',
                            'lineHeight': '60px',
                            'borderWidth': '2px',
                            'borderStyle': 'dashed',
                            'borderRadius': '5px',
                            'textAlign': 'center',
                            'marginBottom': '10px'
                        },
                        multiple=False
                    ),
                    
                    # Message input
                    dbc.InputGroup([
                        dbc.Input(
                            id="message-input",
                            placeholder="Type a message...",
                            type="text"
                        ),
                        dbc.Button(
                            "Send",
                            id="send-button",
                            color="primary"
                        )
                    ])
                ])
            ])
        ], width=6),
        
        # Right panel - Display Panel
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("📊 Display Panel")),
                dbc.CardBody([
                    dbc.Tabs([
                        dbc.Tab(label="Project Summary", tab_id="summary"),
                        dbc.Tab(label="Data Profile", tab_id="profile"),
                        dbc.Tab(label="Quality Assessment", tab_id="quality"),
                        dbc.Tab(label="Agent Logs", tab_id="logs")
                    ], id="display-tabs", active_tab="summary"),
                    
                    html.Div(id="display-content", className="mt-3", style={"maxHeight": "500px", "overflowY": "auto"})
                ])
            ])
        ], width=6)
    ]),
    
    # Page-specific stores
    dcc.Store(id='page-chat-store', data=[]),
    dcc.Store(id='page-project-state', data={})
    
], fluid=True)


# ============================================================================
# PAGE CALLBACKS
# ============================================================================

@callback(
    [Output('chat-messages', 'children'),
     Output('page-chat-store', 'data'),
     Output('message-input', 'value'),
     Output('page-project-state', 'data'),
     Output('global-project-state', 'data')],
    [Input('send-button', 'n_clicks'),
     Input('upload-data', 'contents')],
    [State('message-input', 'value'),
     State('upload-data', 'filename'),
     State('page-chat-store', 'data'),
     State('page-project-state', 'data'),
     State('global-project-state', 'data')]
)
def handle_user_input(n_clicks, upload_contents, message, filename, 
                      chat_data, project_data, global_state):
    """Handle user messages and file uploads."""
    
    if chat_data is None:
        chat_data = []
    if project_data is None:
        project_data = {}
    if global_state is None:
        global_state = {}
    
    triggered_id = ctx.triggered_id
    
    # Handle file upload
    if triggered_id == 'upload-data' and upload_contents:
        content_type, content_string = upload_contents.split(',')
        decoded = base64.b64decode(content_string)
        
        # Create uploads directory
        Path(settings.temp_upload_dir).mkdir(parents=True, exist_ok=True)
        
        file_path = Path(settings.temp_upload_dir) / filename
        with open(file_path, 'wb') as f:
            f.write(decoded)
        
        # Add message to chat
        chat_data.append({
            "role": "user",
            "content": f"📎 Uploaded file: {filename}",
            "timestamp": datetime.now().isoformat()
        })
        
        chat_data.append({
            "role": "agent",
            "content": "File received. Processing with Data Engineer Agent (DAMA UK Quality Assessment)...",
            "timestamp": datetime.now().isoformat(),
            "agent": "System"
        })
        
        # Run Data Engineer Agent
        try:
            agent = DataEngineerAgent(project_id="demo-project")
            result = agent.execute({"data_path": str(file_path)})
            
            # Update project state
            project_data['data_profile'] = result['profile']
            project_data['quality_assessment'] = result.get('quality_assessment', {})
            project_data['ai_analysis'] = result['ai_analysis']
            project_data['data_path'] = str(file_path)
            project_data['cost'] = result.get('cost', 0)
            project_data['filename'] = filename
            
            # Update global state for cross-page access
            global_state['current_project'] = project_data
            
            # Get quality score for summary
            quality_score = result.get('quality_assessment', {}).get('overall_score', 'N/A')
            
            # Add agent response
            chat_data.append({
                "role": "agent",
                "content": f"✅ Data profiling & quality assessment complete!\n\n**Overall Quality Score: {quality_score}%**\n\n{result['ai_analysis']}",
                "timestamp": datetime.now().isoformat(),
                "agent": "DataEngineer",
                "cost": result.get('cost', 0)
            })
            
        except Exception as e:
            chat_data.append({
                "role": "agent",
                "content": f"❌ Error: {str(e)}",
                "timestamp": datetime.now().isoformat(),
                "agent": "System"
            })
    
    # Handle text message
    elif triggered_id == 'send-button' and message:
        chat_data.append({
            "role": "user",
            "content": message,
            "timestamp": datetime.now().isoformat()
        })
        
        chat_data.append({
            "role": "agent",
            "content": "Message received. Upload a CSV file to get started!",
            "timestamp": datetime.now().isoformat(),
            "agent": "System"
        })
    
    # Render chat messages
    chat_display = render_chat_messages(chat_data)
    
    return chat_display, chat_data, "", project_data, global_state


def render_chat_messages(chat_data):
    """Render chat messages as Dash components."""
    if not chat_data:
        return html.Div("No messages yet. Upload a CSV file to begin!", 
                       className="text-muted text-center")
    
    messages = []
    for msg in chat_data:
        is_user = msg['role'] == 'user'
        
        card = dbc.Card([
            dbc.CardBody([
                html.Div([
                    html.Strong(
                        "You" if is_user else f"🤖 {msg.get('agent', 'Agent')}",
                        className="me-2"
                    ),
                    html.Small(
                        msg['timestamp'][:19], 
                        className="text-muted"
                    ),
                    html.Small(
                        f" • ${msg['cost']:.4f}" if 'cost' in msg else "",
                        className="text-success ms-2"
                    )
                ], className="mb-2"),
                html.Div(msg['content'], style={"whiteSpace": "pre-wrap"})
            ])
        ], className="mb-2", color="light" if is_user else "primary", outline=True)
        
        messages.append(card)
    
    return messages


@callback(
    Output('display-content', 'children'),
    [Input('display-tabs', 'active_tab'),
     Input('page-project-state', 'data')]
)
def update_display_panel(active_tab, project_data):
    """Update right panel based on active tab."""
    
    if not project_data:
        return html.Div("No project data available yet.", className="text-muted")
    
    if active_tab == "summary":
        return render_project_summary(project_data)
    elif active_tab == "profile":
        return render_data_profile(project_data)
    elif active_tab == "quality":
        return render_quality_assessment(project_data)
    elif active_tab == "logs":
        return render_agent_logs(project_data)
    
    return html.Div("Select a tab")


def render_project_summary(project_data):
    """Render project summary panel."""
    profile = project_data.get('data_profile', {})
    basic_info = profile.get('basic_info', {})
    quality = project_data.get('quality_assessment', {})
    
    return html.Div([
        html.H5("Project Status", className="mb-3"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Dataset Info"),
                        html.P(f"Rows: {basic_info.get('rows', 'N/A'):,}"),
                        html.P(f"Columns: {basic_info.get('columns', 'N/A')}"),
                        html.P(f"Size: {basic_info.get('memory_usage_mb', 0):.2f} MB")
                    ])
                ])
            ], width=6),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Quality Score"),
                        html.H2(f"{quality.get('overall_score', 'N/A')}%", 
                               className="text-primary"),
                        dbc.Progress(
                            value=quality.get('overall_score', 0),
                            color="success" if quality.get('overall_score', 0) >= 80 else "warning" if quality.get('overall_score', 0) >= 60 else "danger"
                        )
                    ])
                ])
            ], width=6)
        ], className="mb-3"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Cost Tracking"),
                        html.P(f"Total Cost: ${project_data.get('cost', 0):.4f}"),
                        html.P(f"Budget: $50.00"),
                        dbc.Progress(
                            value=(project_data.get('cost', 0) / 50) * 100,
                            color="success"
                        )
                    ])
                ])
            ])
        ])
    ])


def render_data_profile(project_data):
    """Render data profile panel."""
    profile = project_data.get('data_profile', {})
    
    if not profile:
        return html.Div("No profile data available")
    
    columns_info = profile.get('columns', {})
    
    # Create table
    table_data = []
    for col, info in columns_info.items():
        table_data.append({
            "Column": col,
            "Type": info['dtype'],
            "Unique": info['unique_values'],
            "Missing %": f"{info['missing_percentage']:.1f}%"
        })
    
    df_display = pd.DataFrame(table_data)
    
    return html.Div([
        html.H5("Data Profile", className="mb-3"),
        
        dbc.Alert([
            html.H6("Missing Values Overview"),
            html.P(f"Total missing: {profile.get('missing_values', {}).get('total_missing', 0):,}"),
            html.P(f"Average missing: {profile.get('missing_values', {}).get('percentage', 0):.2f}%")
        ], color="info"),
        
        dbc.Table.from_dataframe(df_display, striped=True, bordered=True, hover=True, size="sm")
    ])


def get_severity_color(severity):
    """Get color based on severity level."""
    return {
        "low": "success",
        "medium": "warning", 
        "high": "danger"
    }.get(severity, "secondary")


def get_score_color(score):
    """Get color based on score."""
    if score >= 90:
        return "success"
    elif score >= 70:
        return "warning"
    else:
        return "danger"


def render_quality_assessment(project_data):
    """Render DAMA UK quality assessment panel."""
    quality = project_data.get('quality_assessment', {})
    
    if not quality:
        return html.Div("No quality assessment available")
    
    dimensions = quality.get('dimensions', {})
    
    # Dimension descriptions
    dim_icons = {
        "completeness": "📋",
        "uniqueness": "🔑",
        "consistency": "🔄",
        "timeliness": "⏰",
        "validity": "✅",
        "accuracy": "🎯"
    }
    
    dimension_cards = []
    for dim_name, dim_data in dimensions.items():
        score = dim_data.get('score', 0)
        severity = dim_data.get('severity', 'low')
        issues = dim_data.get('issues', 0)
        description = dim_data.get('description', '')
        
        card = dbc.Card([
            dbc.CardHeader([
                html.Span(f"{dim_icons.get(dim_name, '📊')} ", style={"fontSize": "1.2em"}),
                html.Strong(dim_name.title()),
                dbc.Badge(f"{score}%", color=get_score_color(score), className="ms-2")
            ]),
            dbc.CardBody([
                html.P(description, className="text-muted small"),
                dbc.Progress(value=score, color=get_score_color(score), className="mb-2"),
                dbc.Row([
                    dbc.Col([
                        html.Small(f"Issues: {issues}", className="text-muted")
                    ]),
                    dbc.Col([
                        dbc.Badge(severity.upper(), color=get_severity_color(severity))
                    ], className="text-end")
                ]),
                # Show key details
                render_dimension_details(dim_name, dim_data)
            ])
        ], className="mb-3")
        
        dimension_cards.append(card)
    
    return html.Div([
        html.H5("DAMA UK Data Quality Assessment", className="mb-3"),
        
        # Overall score card
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.H6("Overall Quality Score"),
                        html.H2(f"{quality.get('overall_score', 0)}%", 
                               className=f"text-{get_score_color(quality.get('overall_score', 0))}")
                    ], width=6),
                    dbc.Col([
                        dbc.Progress(
                            value=quality.get('overall_score', 0),
                            color=get_score_color(quality.get('overall_score', 0)),
                            style={"height": "30px"}
                        )
                    ], width=6, className="d-flex align-items-center")
                ])
            ])
        ], className="mb-4", color="light"),
        
        # Dimension cards in 2 columns
        dbc.Row([
            dbc.Col(dimension_cards[:3], width=6),
            dbc.Col(dimension_cards[3:], width=6)
        ])
    ])


def render_dimension_details(dim_name, dim_data):
    """Render specific details for each dimension."""
    details = dim_data.get('details', {})
    
    if dim_name == "completeness":
        low_cols = details.get('low_completeness_columns', [])
        if low_cols:
            return html.Div([
                html.Hr(),
                html.Small("Low completeness columns:", className="text-danger"),
                html.Ul([html.Li(col, className="small") for col in low_cols[:5]])
            ])
    
    elif dim_name == "uniqueness":
        dup_rows = details.get('duplicate_rows', 0)
        key_cols = details.get('potential_key_columns', [])
        content = []
        if dup_rows > 0:
            content.append(html.P(f"⚠️ {dup_rows} duplicate rows found", className="small text-warning mb-1"))
        if key_cols:
            content.append(html.P(f"🔑 Potential keys: {', '.join(key_cols[:3])}", className="small text-success mb-0"))
        if content:
            return html.Div([html.Hr()] + content)
    
    elif dim_name == "consistency":
        issues = details.get('issues_found', [])
        if issues:
            return html.Div([
                html.Hr(),
                html.Small("Issues found:", className="text-warning"),
                html.Ul([html.Li(f"{i['type']}: {i['description']}", className="small") for i in issues[:3]])
            ])
    
    elif dim_name == "validity":
        invalid_cols = details.get('invalid_columns', [])
        if invalid_cols:
            return html.Div([
                html.Hr(),
                html.Small("Columns with validity issues:", className="text-warning"),
                html.Ul([html.Li(col, className="small") for col in invalid_cols[:5]])
            ])
    
    elif dim_name == "accuracy":
        issues = details.get('potential_issues', [])
        if issues:
            return html.Div([
                html.Hr(),
                html.Small("Potential accuracy issues:", className="text-warning"),
                html.Ul([html.Li(f"{i['column']}: {i['description']}", className="small") for i in issues[:3]])
            ])
    
    return None


def render_agent_logs(project_data):
    """Render agent activity logs."""
    quality = project_data.get('quality_assessment', {})
    
    return html.Div([
        html.H5("Agent Activity", className="mb-3"),
        dbc.Alert([
            html.P("🤖 DataEngineer: Completed data profiling & DAMA UK quality assessment"),
            html.P(f"Cost: ${project_data.get('cost', 0):.4f}"),
            html.P(f"Overall Quality Score: {quality.get('overall_score', 'N/A')}%"),
            html.P("Status: ✅ Success")
        ], color="success")
    ])
