# ML Multi-Agent System - Implementation Plan for Cursor

## Project Overview

Build an intelligent multi-agent ML system where specialist AI agents collaborate to automate machine learning workflows from data ingestion to model deployment.

**Tech Stack:**
- **Frontend**: Dash (Plotly Dash) with multi-page architecture
- **Backend**: FastAPI
- **Agent Framework**: CrewAI (simpler than LangChain for multi-agent)
- **LLM**: Anthropic Claude API
- **Experiment Tracking**: Weights & Biases (wandb)
- **ML Libraries**: scikit-learn, XGBoost, pandas, numpy
- **Database**: SQLite (local development) → PostgreSQL (production)
- **State Management**: Redis (optional for Release 2+)
- **Deployment**: Local Python environment (no Docker initially)

---

## Project Structure

```
ml-agent-system/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── config/
│   ├── __init__.py
│   ├── settings.py          # Environment variables, API keys
│   └── agent_configs.py     # Agent role definitions
│
├── agents/
│   ├── __init__.py
│   ├── base_agent.py        # Abstract base class
│   ├── lead_architect.py
│   ├── data_engineer.py
│   ├── data_analyst.py
│   ├── visualization.py     # NEW: Advanced visualization & reporting
│   ├── research_scientist.py
│   ├── ml_engineer.py
│   ├── mlops.py            # NEW: Model deployment & monitoring
│   ├── security.py         # NEW: Data security & compliance
│   ├── qa_tester.py
│   └── documentation.py
│
├── orchestration/
│   ├── __init__.py
│   ├── workflow_manager.py  # Coordinates agent execution
│   ├── state_manager.py     # Tracks project state
│   └── cost_tracker.py      # Monitors API costs
│
├── ui/
│   ├── __init__.py
│   ├── app.py               # Main Dash application with page routing
│   ├── pages/
│   │   ├── __init__.py
│   │   ├── home.py          # Main chat + display interface
│   │   ├── projects.py      # Project management
│   │   ├── analytics.py     # Cross-project analytics
│   │   └── settings.py      # Configuration
│   ├── components/
│   │   ├── __init__.py
│   │   ├── chat_interface.py
│   │   ├── display_panel.py
│   │   ├── project_summary.py
│   │   └── navbar.py        # Navigation bar
│   └── assets/
│       └── styles.css
│
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── projects.py
│   │   └── agents.py
│   └── models/
│       ├── __init__.py
│       └── schemas.py       # Pydantic models
│
├── data/
│   ├── uploads/             # User uploaded datasets
│   ├── processed/           # Cleaned datasets
│   ├── models/              # Trained model artifacts
│   └── projects.db          # SQLite database
│
├── utils/
│   ├── __init__.py
│   ├── logger.py
│   ├── validators.py
│   └── helpers.py
│
└── tests/
    ├── __init__.py
    ├── test_agents/
    ├── test_orchestration/
    └── test_api/
```

---

## Complete Agent Team Overview

This system includes 10 specialized agents that work together:

### Core Workflow Agents (Release 1-2)
1. **Lead Architect Agent** 🎯 - Orchestrates workflow, makes strategic decisions
2. **Data Engineer Agent** ⚙️ - Data quality, cleaning, feature engineering
3. **Data Analyst Agent** 📊 - Statistical analysis, basic EDA
4. **ML Engineer Agent** 🔧 - Model training, evaluation, hyperparameter tuning

### Specialized Support Agents (Release 3-4)
5. **Visualization Agent** 🎨 - Advanced charts, interactive dashboards, presentation-ready graphics
6. **Research Scientist Agent** 📚 - Algorithm selection, literature review, methodology validation
7. **MLOps Agent** 🚀 - Model deployment, monitoring, CI/CD, lifecycle management
8. **Security Agent** 🔒 - PII detection, compliance (GDPR/HIPAA), data anonymization, audit logging

### Quality & Documentation Agents (Release 3-4)
9. **QA/Testing Agent** ✓ - Model validation, robustness testing, reproducibility checks
10. **Documentation Agent** 📝 - Technical docs, executive summaries, deployment guides

**Agent Interaction Pattern:**
```
User Request → Lead Architect (creates plan)
    ↓
Security Agent (validates data safety)
    ↓
Data Engineer (cleans data) → Data Analyst (EDA)
    ↓                              ↓
Research Scientist (suggests algorithms) ← Visualization Agent (creates charts)
    ↓
ML Engineer (trains models)
    ↓
QA Agent (validates) → MLOps Agent (deploys)
    ↓
Documentation Agent (creates reports)
    ↓
User receives final deliverables
```

---

## RELEASE 1: Foundation MVP (Weeks 1-6)

### Goal
Prove the concept: Single agent can profile a dataset and display results in a Dash interface.

### Features
1. ✅ Dash chat interface (left panel)
2. ✅ Data upload capability (CSV only)
3. ✅ Single Data Engineer agent - profiles data
4. ✅ Display panel (right) shows data summary
5. ✅ wandb integration for logging
6. ✅ Basic cost tracking

---

### Implementation Specs for Cursor

#### 1.1 Project Setup

**File: `requirements.txt`**
```txt
# Web Framework
dash==2.14.2
dash-bootstrap-components==1.5.0
plotly==5.18.0

# API
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.0
pydantic-settings==2.1.0

# AI/ML
anthropic==0.7.8
crewai==0.1.25
langchain==0.0.350

# ML Libraries
pandas==2.1.3
numpy==1.26.2
scikit-learn==1.3.2
xgboost==2.0.2

# Experiment Tracking & MLOps
wandb==0.16.1
mlflow==2.9.2

# Visualization
seaborn==0.13.0
matplotlib==3.8.2
kaleido==0.2.1  # For static image export

# Security & Compliance
cryptography==41.0.7
hashlib==20081119  # Built-in, listed for clarity

# Model Interpretability
shap==0.43.0
lime==0.2.0.1

# Database
sqlalchemy==2.0.23
redis==5.0.1

# Testing
pytest==7.4.3
pytest-cov==4.1.0
hypothesis==6.92.2

# Utilities
python-dotenv==1.0.0
requests==2.31.0
aiofiles==23.2.1
pyyaml==6.0.1
click==8.1.7  # For CLI tools

# Data Quality
great-expectations==0.18.8
pandera==0.17.2

# Logging & Monitoring
prometheus-client==0.19.0
python-json-logger==2.0.7
```

**File: `.env.example`**
```
ANTHROPIC_API_KEY=your_api_key_here
WANDB_API_KEY=your_wandb_key_here
WANDB_PROJECT=ml-agent-system
DATABASE_URL=sqlite:///./data/projects.db
LOG_LEVEL=INFO
MAX_BUDGET_DEFAULT=50
```

**File: `config/settings.py`**
```python
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    anthropic_api_key: str
    wandb_api_key: str
    wandb_project: str = "ml-agent-system"
    
    # Database
    database_url: str = "sqlite:///./data/projects.db"
    
    # System
    log_level: str = "INFO"
    max_budget_default: float = 50.0
    temp_upload_dir: str = "./data/uploads"
    processed_data_dir: str = "./data/processed"
    models_dir: str = "./data/models"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()
```

---

#### 1.2 Base Agent Class

**File: `agents/base_agent.py`**
```python
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import anthropic
from config.settings import settings
import wandb
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(self, project_id: str, agent_name: str):
        self.project_id = project_id
        self.agent_name = agent_name
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.cost = 0.0
        self.start_time = None
        self.end_time = None
        
    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent's task.
        
        Args:
            context: Dictionary containing task context (data paths, parameters, etc.)
            
        Returns:
            Dictionary containing results and metadata
        """
        pass
    
    def _call_claude(self, 
                     messages: list, 
                     system: str = "",
                     max_tokens: int = 4096,
                     model: str = "claude-sonnet-4-20250514") -> Dict[str, Any]:
        """
        Call Claude API and track costs.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            system: System prompt
            max_tokens: Maximum tokens in response
            model: Claude model to use
            
        Returns:
            Dict with 'content' and 'usage' keys
        """
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages
            )
            
            # Calculate cost (approximate)
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            
            # Pricing for Sonnet 4 (update as needed)
            input_cost = (input_tokens / 1_000_000) * 3.00
            output_cost = (output_tokens / 1_000_000) * 15.00
            call_cost = input_cost + output_cost
            
            self.cost += call_cost
            
            logger.info(f"{self.agent_name} - API call cost: ${call_cost:.4f}")
            
            return {
                "content": response.content[0].text,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cost": call_cost
                }
            }
            
        except Exception as e:
            logger.error(f"{self.agent_name} - Claude API error: {str(e)}")
            raise
    
    def _log_to_wandb(self, metrics: Dict[str, Any]):
        """Log metrics to wandb."""
        try:
            wandb.log({
                f"{self.agent_name}/{k}": v 
                for k, v in metrics.items()
            })
        except Exception as e:
            logger.warning(f"wandb logging failed: {str(e)}")
    
    def start(self):
        """Mark agent execution start."""
        self.start_time = datetime.now()
        logger.info(f"{self.agent_name} started at {self.start_time}")
        
    def complete(self):
        """Mark agent execution complete."""
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        logger.info(f"{self.agent_name} completed in {duration:.2f}s, cost: ${self.cost:.4f}")
        
        self._log_to_wandb({
            "duration_seconds": duration,
            "total_cost": self.cost
        })
```

---

#### 1.3 Data Engineer Agent (Release 1)

**File: `agents/data_engineer.py`**
```python
import pandas as pd
from typing import Dict, Any
import json
from pathlib import Path
from agents.base_agent import BaseAgent
import logging

logger = logging.getLogger(__name__)

class DataEngineerAgent(BaseAgent):
    """Agent responsible for data profiling and quality checks."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "DataEngineer")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Profile uploaded dataset.
        
        Args:
            context: Must contain 'data_path' key with path to CSV file
            
        Returns:
            Dict with profiling results
        """
        self.start()
        
        data_path = context.get('data_path')
        if not data_path:
            raise ValueError("data_path not provided in context")
        
        # Load data
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        
        # Basic profiling
        profile = self._profile_data(df)
        
        # Get AI analysis
        ai_analysis = self._analyze_with_claude(profile)
        
        # Combine results
        result = {
            "status": "success",
            "profile": profile,
            "ai_analysis": ai_analysis,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _profile_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate statistical profile of dataset."""
        
        profile = {
            "basic_info": {
                "rows": len(df),
                "columns": len(df.columns),
                "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2
            },
            "columns": {},
            "missing_values": {},
            "duplicates": int(df.duplicated().sum()),
            "numeric_summary": {}
        }
        
        # Per-column analysis
        for col in df.columns:
            col_data = df[col]
            
            profile["columns"][col] = {
                "dtype": str(col_data.dtype),
                "unique_values": int(col_data.nunique()),
                "missing_count": int(col_data.isna().sum()),
                "missing_percentage": float(col_data.isna().mean() * 100)
            }
            
            # Numeric columns
            if pd.api.types.is_numeric_dtype(col_data):
                profile["numeric_summary"][col] = {
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "median": float(col_data.median())
                }
        
        # Overall missing values
        profile["missing_values"] = {
            "total_missing": int(df.isna().sum().sum()),
            "percentage": float(df.isna().mean().mean() * 100)
        }
        
        return profile
    
    def _analyze_with_claude(self, profile: Dict[str, Any]) -> str:
        """Use Claude to analyze data quality and suggest actions."""
        
        system_prompt = """You are a data quality expert. Analyze the provided dataset profile and:

1. Identify critical issues (high missing values, potential data quality problems)
2. Suggest appropriate handling strategies
3. Flag any unusual patterns
4. Be concise and actionable

Format your response in clear sections."""

        user_message = f"""Analyze this dataset profile:

{json.dumps(profile, indent=2)}

Provide a concise analysis with recommendations."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=2000
        )
        
        return response["content"]
```

---

#### 1.4 Dash Application (Multi-Page Architecture)

**File: `ui/app.py` (Main Application)**
```python
import dash
from dash import Dash, html, dcc
import dash_bootstrap_components as dbc
from config.settings import settings

# Initialize Dash app with multi-page support
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    use_pages=True,  # Enable multi-page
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
    app.run_server(debug=True, port=8050)
```

**File: `ui/pages/home.py` (Main Chat Interface Page)**
```python
import dash
from dash import html, dcc, Input, Output, State, callback, ctx
import dash_bootstrap_components as dbc
from pathlib import Path
import json
from datetime import datetime
import pandas as pd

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
                        dbc.Tab(label="Agent Logs", tab_id="logs")
                    ], id="display-tabs", active_tab="summary"),
                    
                    html.Div(id="display-content", className="mt-3")
                ])
            ])
        ], width=6)
    ]),
    
    # Page-specific stores
    dcc.Store(id='page-chat-store', data=[]),
    dcc.Store(id='page-project-state', data={})
    
], fluid=True)


# ============================================================================
# PAGE CALLBACKS (using @callback instead of @app.callback)
# ============================================================================

@callback(
    [Output('chat-messages', 'children'),
     Output('page-chat-store', 'data'),
     Output('message-input', 'value'),
     Output('page-project-state', 'data'),
     Output('global-project-state', 'data')],  # Update global state too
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
        import base64
        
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
            "content": "File received. Processing with Data Engineer Agent...",
            "timestamp": datetime.now().isoformat(),
            "agent": "System"
        })
        
        # Run Data Engineer Agent
        try:
            agent = DataEngineerAgent(project_id="demo-project")
            result = agent.execute({"data_path": str(file_path)})
            
            # Update project state
            project_data['data_profile'] = result['profile']
            project_data['ai_analysis'] = result['ai_analysis']
            project_data['data_path'] = str(file_path)
            project_data['cost'] = result.get('cost', 0)
            project_data['filename'] = filename
            
            # Update global state for cross-page access
            global_state['current_project'] = project_data
            
            # Add agent response
            chat_data.append({
                "role": "agent",
                "content": f"✅ Data profiling complete!\n\n{result['ai_analysis']}",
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
    elif active_tab == "logs":
        return render_agent_logs(project_data)
    
    return html.Div("Select a tab")


def render_project_summary(project_data):
    """Render project summary panel."""
    profile = project_data.get('data_profile', {})
    basic_info = profile.get('basic_info', {})
    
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
                        html.H6("Cost Tracking"),
                        html.P(f"Total Cost: ${project_data.get('cost', 0):.4f}"),
                        html.P(f"Budget: $50.00"),
                        dbc.Progress(
                            value=(project_data.get('cost', 0) / 50) * 100,
                            color="success"
                        )
                    ])
                ])
            ], width=6)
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
        
        dbc.Table.from_dataframe(df_display, striped=True, bordered=True, hover=True)
    ])


def render_agent_logs(project_data):
    """Render agent activity logs."""
    return html.Div([
        html.H5("Agent Activity", className="mb-3"),
        dbc.Alert([
            html.P("🤖 DataEngineer: Completed data profiling"),
            html.P(f"Cost: ${project_data.get('cost', 0):.4f}"),
            html.P("Status: ✅ Success")
        ], color="success")
    ])
```

**File: `ui/pages/projects.py` (Project Management Page)**
```python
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
```

**File: `ui/pages/analytics.py` (Cross-Project Analytics)**
```python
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
```

**File: `ui/pages/settings.py` (Settings Page)**
```python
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
```

---

#### 1.5 Utility Functions

**File: `utils/logger.py`**
```python
import logging
import sys
from pathlib import Path

def setup_logger(name: str, log_file: str = None, level=logging.INFO):
    """Set up logger with file and console handlers."""
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(console_format)
        logger.addHandler(file_handler)
    
    return logger
```

---

### Release 1 Testing Instructions

**For Cursor: Create test file `tests/test_release_1.py`**

```python
import pytest
from pathlib import Path
import pandas as pd
from agents.data_engineer import DataEngineerAgent

def test_data_engineer_basic():
    """Test Data Engineer agent with sample data."""
    
    # Create sample CSV
    test_data = pd.DataFrame({
        'id': range(100),
        'value': [i * 2 for i in range(100)],
        'category': ['A', 'B'] * 50,
        'missing_col': [None if i % 5 == 0 else i for i in range(100)]
    })
    
    test_file = Path("./data/test_sample.csv")
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(test_file, index=False)
    
    # Run agent
    agent = DataEngineerAgent(project_id="test-001")
    result = agent.execute({"data_path": str(test_file)})
    
    # Assertions
    assert result['status'] == 'success'
    assert 'profile' in result
    assert result['profile']['basic_info']['rows'] == 100
    assert result['profile']['basic_info']['columns'] == 4
    assert 'ai_analysis' in result
    
    # Cleanup
    test_file.unlink()

if __name__ == "__main__":
    test_data_engineer_basic()
    print("✅ All tests passed!")
```

---

## RELEASE 2: Core Agent Team (Weeks 7-14)

### Goal
Build 4-agent sequential workflow: Lead Architect → Data Engineer → Data Analyst → ML Engineer

### New Features
- Lead Architect agent (orchestrates workflow)
- Data Analyst agent (generates EDA report)
- ML Engineer agent (trains XGBoost model)
- Agent-to-agent communication
- Project state persistence (SQLite)
- Enhanced display panel (live agent status)

---

### Implementation Specs

#### 2.1 Lead Architect Agent

**File: `agents/lead_architect.py`**
```python
from agents.base_agent import BaseAgent
from typing import Dict, Any, List
import json

class LeadArchitectAgent(BaseAgent):
    """Orchestrates overall ML workflow and makes strategic decisions."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "LeadArchitect")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze project requirements and create execution plan.
        
        Args:
            context: User's project description and constraints
            
        Returns:
            Execution plan with agent assignments
        """
        self.start()
        
        user_request = context.get('user_request', '')
        data_profile = context.get('data_profile', {})
        
        # Generate plan using Claude
        plan = self._create_execution_plan(user_request, data_profile)
        
        result = {
            "status": "success",
            "execution_plan": plan,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _create_execution_plan(self, user_request: str, 
                               data_profile: Dict) -> Dict[str, Any]:
        """Use Claude to create intelligent execution plan."""
        
        system_prompt = """You are a Lead ML Architect. Given a user's ML project request and data profile:

1. Determine the ML problem type (classification, regression, clustering, etc.)
2. Identify which agents should be activated and in what order
3. Specify key parameters for each agent
4. Estimate time and cost

Available agents:
- DataEngineer: Data cleaning, feature engineering, quality checks
- DataAnalyst: EDA, statistical analysis, basic charts
- Visualization: Advanced charts, interactive dashboards, executive presentations
- ResearchScientist: Algorithm selection, literature review, methodology
- MLEngineer: Model training, hyperparameter tuning, evaluation
- MLOps: Model deployment, monitoring, CI/CD pipelines
- Security: PII detection, compliance (GDPR/HIPAA), data anonymization
- QATester: Validation, testing, reproducibility checks
- Documentation: Technical docs, reports, deployment guides

Output valid JSON with this structure:
{
  "problem_type": "binary_classification",
  "agents_sequence": [
    {"agent": "Security", "tasks": ["scan_pii", "check_compliance"]},
    {"agent": "DataEngineer", "tasks": ["handle_missing", "encode_categoricals"]},
    {"agent": "DataAnalyst", "tasks": ["correlation_analysis", "feature_importance"]},
    {"agent": "Visualization", "tasks": ["create_dashboard", "executive_summary"]},
    {"agent": "MLEngineer", "tasks": ["train_xgboost", "evaluate"]},
    {"agent": "MLOps", "tasks": ["deploy_api", "setup_monitoring"]},
    {"agent": "Documentation", "tasks": ["technical_report", "deployment_guide"]}
  ],
  "estimated_time_minutes": 45,
  "estimated_cost": 8.00
}"""

        user_message = f"""User Request: {user_request}

Data Profile Summary:
- Rows: {data_profile.get('basic_info', {}).get('rows', 'Unknown')}
- Columns: {data_profile.get('basic_info', {}).get('columns', 'Unknown')}
- Missing values: {data_profile.get('missing_values', {}).get('percentage', 0):.1f}%

Create execution plan."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=2000
        )
        
        # Parse JSON from response
        try:
            plan = json.loads(response["content"])
        except:
            # Fallback to default plan if JSON parsing fails
            plan = {
                "problem_type": "classification",
                "agents_sequence": [
                    {"agent": "DataEngineer", "tasks": ["profile_data"]},
                    {"agent": "DataAnalyst", "tasks": ["eda"]},
                    {"agent": "MLEngineer", "tasks": ["train_model"]}
                ],
                "estimated_time_minutes": 20,
                "estimated_cost": 3.00
            }
        
        return plan
```

---

#### 2.2 Data Analyst Agent

**File: `agents/data_analyst.py`**
```python
from agents.base_agent import BaseAgent
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any
from pathlib import Path
import json

class DataAnalystAgent(BaseAgent):
    """Performs exploratory data analysis and generates visualizations."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "DataAnalyst")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate EDA report with visualizations.
        
        Args:
            context: Must contain 'data_path'
            
        Returns:
            Dict with EDA results and chart paths
        """
        self.start()
        
        data_path = context['data_path']
        df = pd.read_csv(data_path)
        
        # Generate analysis
        analysis = {
            "correlation_matrix": self._correlation_analysis(df),
            "distributions": self._analyze_distributions(df),
            "charts": self._generate_charts(df, context['project_id'])
        }
        
        # Get AI insights
        insights = self._get_ai_insights(df, analysis)
        
        result = {
            "status": "success",
            "analysis": analysis,
            "insights": insights,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _correlation_analysis(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate correlations between numeric columns."""
        numeric_cols = df.select_dtypes(include=['number']).columns
        
        if len(numeric_cols) < 2:
            return {}
        
        corr_matrix = df[numeric_cols].corr()
        
        # Convert to dict for JSON serialization
        return corr_matrix.to_dict()
    
    def _analyze_distributions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze distributions of numeric columns."""
        numeric_cols = df.select_dtypes(include=['number']).columns
        
        distributions = {}
        for col in numeric_cols:
            distributions[col] = {
                "skewness": float(df[col].skew()),
                "kurtosis": float(df[col].kurtosis()),
                "outliers_iqr": self._detect_outliers_iqr(df[col])
            }
        
        return distributions
    
    def _detect_outliers_iqr(self, series: pd.Series) -> int:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return int(outliers)
    
    def _generate_charts(self, df: pd.DataFrame, project_id: str) -> List[str]:
        """Generate and save visualization charts."""
        charts_dir = Path(f"./data/charts/{project_id}")
        charts_dir.mkdir(parents=True, exist_ok=True)
        
        chart_paths = []
        
        # Distribution plots for numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns[:5]  # Limit to 5
        
        for col in numeric_cols:
            fig = px.histogram(df, x=col, title=f"Distribution of {col}")
            chart_path = charts_dir / f"{col}_distribution.html"
            fig.write_html(str(chart_path))
            chart_paths.append(str(chart_path))
        
        return chart_paths
    
    def _get_ai_insights(self, df: pd.DataFrame, 
                        analysis: Dict[str, Any]) -> str:
        """Use Claude to generate insights from EDA."""
        
        system_prompt = """You are a data scientist analyzing EDA results. Provide:
1. Key findings from the data
2. Potential issues or concerns
3. Recommendations for feature engineering
4. Suggestions for modeling approach

Be specific and actionable."""

        # Prepare summary for Claude
        summary = {
            "shape": df.shape,
            "numeric_columns": len(df.select_dtypes(include=['number']).columns),
            "categorical_columns": len(df.select_dtypes(include=['object']).columns),
            "has_high_correlations": any(
                abs(v) > 0.8 
                for row in analysis.get('correlation_matrix', {}).values()
                for k, v in row.items()
            ),
            "distributions_summary": analysis.get('distributions', {})
        }
        
        user_message = f"""EDA Summary:
{json.dumps(summary, indent=2)}

Provide key insights and recommendations."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=1500
        )
        
        return response["content"]
```

---

#### 2.3 ML Engineer Agent (Basic)

**File: `agents/ml_engineer.py`**
```python
from agents.base_agent import BaseAgent
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import joblib
from typing import Dict, Any
from pathlib import Path

class MLEngineerAgent(BaseAgent):
    """Trains and evaluates ML models."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "MLEngineer")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train ML model.
        
        Args:
            context: Must contain 'data_path', 'target_column'
            
        Returns:
            Dict with model performance metrics
        """
        self.start()
        
        data_path = context['data_path']
        target_column = context.get('target_column', None)
        
        if not target_column:
            raise ValueError("target_column must be specified")
        
        # Load and prepare data
        df = pd.read_csv(data_path)
        X, y = self._prepare_data(df, target_column)
        
        # Train model
        model, metrics = self._train_xgboost(X, y)
        
        # Save model
        model_path = self._save_model(model, context['project_id'])
        
        result = {
            "status": "success",
            "metrics": metrics,
            "model_path": model_path,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _prepare_data(self, df: pd.DataFrame, 
                     target_column: str) -> tuple:
        """Prepare features and target."""
        
        # Simple preparation - just numeric columns
        X = df.select_dtypes(include=['number']).drop(columns=[target_column], errors='ignore')
        y = df[target_column]
        
        # Handle missing values (simple strategy)
        X = X.fillna(X.mean())
        
        return X, y
    
    def _train_xgboost(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """Train XGBoost model."""
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average='weighted')),
            "recall": float(recall_score(y_test, y_pred, average='weighted')),
            "f1": float(f1_score(y_test, y_pred, average='weighted'))
        }
        
        return model, metrics
    
    def _save_model(self, model, project_id: str) -> str:
        """Save trained model."""
        models_dir = Path(f"./data/models/{project_id}")
        models_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = models_dir / "model.pkl"
        joblib.dump(model, model_path)
        
        return str(model_path)
```

---

#### 2.4 Workflow Manager (Orchestration)

**File: `orchestration/workflow_manager.py`**
```python
from typing import Dict, Any, List
from agents.lead_architect import LeadArchitectAgent
from agents.data_engineer import DataEngineerAgent
from agents.data_analyst import DataAnalystAgent
from agents.ml_engineer import MLEngineerAgent
import logging

logger = logging.getLogger(__name__)

class WorkflowManager:
    """Manages execution of multi-agent workflows."""
    
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.agents = {}
        self.execution_log = []
        
    def run_workflow(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute full agent workflow.
        
        Args:
            context: Initial context with data_path, user_request, etc.
            
        Returns:
            Final results from all agents
        """
        results = {"project_id": self.project_id, "agents": {}}
        
        try:
            # Step 1: Lead Architect creates plan
            logger.info("Step 1: Lead Architect planning...")
            lead = LeadArchitectAgent(self.project_id)
            plan_result = lead.execute(context)
            results["agents"]["LeadArchitect"] = plan_result
            results["execution_plan"] = plan_result["execution_plan"]
            
            # Step 2: Execute agents in sequence
            agents_sequence = plan_result["execution_plan"]["agents_sequence"]
            
            for agent_spec in agents_sequence:
                agent_name = agent_spec["agent"]
                tasks = agent_spec.get("tasks", [])
                
                logger.info(f"Executing {agent_name}...")
                
                if agent_name == "DataEngineer":
                    agent = DataEngineerAgent(self.project_id)
                    agent_result = agent.execute(context)
                    results["agents"]["DataEngineer"] = agent_result
                    
                    # Update context with results
                    context['data_profile'] = agent_result.get('profile', {})
                
                elif agent_name == "DataAnalyst":
                    agent = DataAnalystAgent(self.project_id)
                    agent_result = agent.execute(context)
                    results["agents"]["DataAnalyst"] = agent_result
                
                elif agent_name == "MLEngineer":
                    agent = MLEngineerAgent(self.project_id)
                    agent_result = agent.execute(context)
                    results["agents"]["MLEngineer"] = agent_result
            
            results["status"] = "success"
            
        except Exception as e:
            logger.error(f"Workflow failed: {str(e)}")
            results["status"] = "failed"
            results["error"] = str(e)
        
        return results
```

---

### Release 2 - Updated Dash App

Update `ui/app.py` to integrate workflow manager:

```python
# Add to imports
from orchestration.workflow_manager import WorkflowManager

# Update the upload callback to use WorkflowManager
@app.callback(...)
def handle_user_input(...):
    # ... existing code ...
    
    # When file is uploaded
    if triggered_id == 'upload-data' and upload_contents:
        # ... file saving code ...
        
        # Run full workflow
        try:
            chat_data.append({
                "role": "agent",
                "content": "Starting multi-agent workflow...",
                "timestamp": datetime.now().isoformat(),
                "agent": "System"
            })
            
            workflow = WorkflowManager(project_id="demo-project")
            
            workflow_context = {
                "data_path": str(file_path),
                "user_request": "Analyze this dataset and build a classification model",
                "target_column": None  # Will be inferred or asked
            }
            
            results = workflow.run_workflow(workflow_context)
            
            # Update project state with all results
            project_data.update(results)
            
            # Add summary to chat
            chat_data.append({
                "role": "agent",
                "content": f"✅ Workflow complete!\n\nAgents executed: {len(results.get('agents', {}))}\nTotal cost: ${sum(r.get('cost', 0) for r in results.get('agents', {}).values()):.4f}",
                "timestamp": datetime.now().isoformat(),
                "agent": "WorkflowManager"
            })
            
        except Exception as e:
            chat_data.append({
                "role": "agent",
                "content": f"❌ Workflow error: {str(e)}",
                "timestamp": datetime.now().isoformat(),
                "agent": "System"
            })
    
    # ... rest of callback ...
```

---

## RELEASE 3-5: Quick Reference

### Release 3: Intelligence & Collaboration (Weeks 15-24)
**Focus:** Research Scientist agent, QA agent, agent-to-agent messaging, algorithm selection, hyperparameter tuning with wandb sweeps

**Key files to create:**
- `agents/research_scientist.py` - Algorithm recommendation
- `agents/qa_tester.py` - Model validation
- `orchestration/message_bus.py` - Agent communication
- `utils/wandb_integration.py` - Enhanced wandb tracking

---

### Release 3 - New Specialized Agent Implementations

#### 3.1 Visualization Agent

**File: `agents/visualization.py`**
```python
from agents.base_agent import BaseAgent
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, List
from pathlib import Path
import json

class VisualizationAgent(BaseAgent):
    """Creates advanced visualizations and interactive dashboards."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "Visualization")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate publication-quality visualizations.
        
        Args:
            context: Must contain 'data_path', optional 'chart_types', 'target_column'
            
        Returns:
            Dict with visualization paths and interactive dashboard
        """
        self.start()
        
        data_path = context['data_path']
        chart_types = context.get('chart_types', ['all'])
        target_column = context.get('target_column', None)
        
        df = pd.read_csv(data_path)
        
        # Generate visualizations
        charts = self._generate_visualizations(df, chart_types, target_column)
        
        # Create interactive dashboard
        dashboard_path = self._create_dashboard(df, charts, context['project_id'])
        
        # Get AI insights on visualization choices
        insights = self._get_visualization_insights(df, charts)
        
        result = {
            "status": "success",
            "charts": charts,
            "dashboard_path": dashboard_path,
            "insights": insights,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _generate_visualizations(self, df: pd.DataFrame, 
                                 chart_types: List[str],
                                 target_column: str = None) -> Dict[str, str]:
        """Generate various chart types."""
        charts = {}
        
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Correlation heatmap
        if 'correlation' in chart_types or 'all' in chart_types:
            if len(numeric_cols) > 1:
                charts['correlation'] = self._create_correlation_heatmap(df, numeric_cols)
        
        # Distribution plots
        if 'distributions' in chart_types or 'all' in chart_types:
            charts['distributions'] = self._create_distribution_plots(df, numeric_cols)
        
        # Feature importance (if target specified)
        if target_column and ('importance' in chart_types or 'all' in chart_types):
            charts['importance'] = self._create_feature_importance(df, target_column)
        
        # Time series (if date columns exist)
        date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        if date_cols and ('timeseries' in chart_types or 'all' in chart_types):
            charts['timeseries'] = self._create_timeseries_plots(df, date_cols)
        
        return charts
    
    def _create_correlation_heatmap(self, df: pd.DataFrame, 
                                   numeric_cols: List[str]) -> str:
        """Create correlation heatmap with annotations."""
        corr_matrix = df[numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            xaxis_title="Features",
            yaxis_title="Features",
            width=800,
            height=800
        )
        
        chart_path = f"./data/charts/{self.project_id}/correlation_heatmap.html"
        Path(chart_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(chart_path)
        
        return chart_path
    
    def _create_distribution_plots(self, df: pd.DataFrame, 
                                   numeric_cols: List[str]) -> str:
        """Create subplots of distributions."""
        n_cols = min(len(numeric_cols), 6)  # Max 6 charts
        cols_to_plot = numeric_cols[:n_cols]
        
        rows = (n_cols + 1) // 2
        fig = make_subplots(
            rows=rows, cols=2,
            subplot_titles=cols_to_plot
        )
        
        for i, col in enumerate(cols_to_plot):
            row = (i // 2) + 1
            col_pos = (i % 2) + 1
            
            fig.add_trace(
                go.Histogram(x=df[col], name=col, showlegend=False),
                row=row, col=col_pos
            )
        
        fig.update_layout(
            title_text="Feature Distributions",
            height=300 * rows,
            showlegend=False
        )
        
        chart_path = f"./data/charts/{self.project_id}/distributions.html"
        fig.write_html(chart_path)
        
        return chart_path
    
    def _create_feature_importance(self, df: pd.DataFrame, 
                                   target: str) -> str:
        """Create feature importance visualization using simple correlation."""
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        
        if target not in numeric_cols:
            return None
        
        # Calculate correlation with target
        correlations = df[numeric_cols].corrwith(df[target]).abs().sort_values(ascending=True)
        correlations = correlations[correlations.index != target]
        
        fig = go.Figure(go.Bar(
            x=correlations.values,
            y=correlations.index,
            orientation='h',
            marker=dict(color=correlations.values, colorscale='Viridis')
        ))
        
        fig.update_layout(
            title=f"Feature Importance (Correlation with {target})",
            xaxis_title="Absolute Correlation",
            yaxis_title="Features",
            height=max(400, len(correlations) * 30)
        )
        
        chart_path = f"./data/charts/{self.project_id}/feature_importance.html"
        fig.write_html(chart_path)
        
        return chart_path
    
    def _create_timeseries_plots(self, df: pd.DataFrame, 
                                 date_cols: List[str]) -> str:
        """Create time series visualizations."""
        # Implementation for time series charts
        pass
    
    def _create_dashboard(self, df: pd.DataFrame, charts: Dict[str, str],
                         project_id: str) -> str:
        """Create interactive Dash dashboard combining all charts."""
        # This would create a standalone dashboard HTML
        dashboard_path = f"./data/dashboards/{project_id}/main_dashboard.html"
        Path(dashboard_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Create HTML dashboard with all charts
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ML Project Dashboard</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .chart-container {{ margin: 20px 0; }}
                h1 {{ color: #333; }}
            </style>
        </head>
        <body>
            <h1>ML Project Dashboard</h1>
            <div class="chart-container">
                <!-- Charts would be embedded here -->
                <p>Interactive charts: {list(charts.keys())}</p>
            </div>
        </body>
        </html>
        """
        
        with open(dashboard_path, 'w') as f:
            f.write(html_content)
        
        return dashboard_path
    
    def _get_visualization_insights(self, df: pd.DataFrame, 
                                    charts: Dict[str, str]) -> str:
        """Use Claude to interpret visualizations and provide insights."""
        
        system_prompt = """You are a data visualization expert. Based on the charts created:
1. Explain what key patterns are visible
2. Suggest additional visualizations that would be valuable
3. Recommend how to present these to stakeholders

Be specific and actionable."""

        summary = {
            "dataset_size": df.shape,
            "charts_created": list(charts.keys()),
            "numeric_features": len(df.select_dtypes(include=['number']).columns),
            "categorical_features": len(df.select_dtypes(include=['object']).columns)
        }
        
        user_message = f"""Charts created: {json.dumps(summary, indent=2)}

Provide insights on the visualizations and suggestions for stakeholder presentation."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=1500
        )
        
        return response["content"]
```

---

#### 3.2 MLOps Agent

**File: `agents/mlops.py`**
```python
from agents.base_agent import BaseAgent
from typing import Dict, Any
import joblib
import json
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class MLOpsAgent(BaseAgent):
    """Handles model deployment, monitoring, and lifecycle management."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "MLOps")
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deploy model and set up monitoring.
        
        Args:
            context: Must contain 'model_path', optional 'deployment_type'
            
        Returns:
            Dict with deployment info and monitoring setup
        """
        self.start()
        
        model_path = context['model_path']
        deployment_type = context.get('deployment_type', 'api')
        
        # Create deployment artifacts
        api_code = self._create_serving_api(model_path)
        monitoring_config = self._setup_monitoring(model_path)
        deployment_guide = self._generate_deployment_guide(deployment_type)
        
        # Version the model
        version_info = self._version_model(model_path)
        
        result = {
            "status": "success",
            "api_code_path": api_code,
            "monitoring_config": monitoring_config,
            "deployment_guide": deployment_guide,
            "version_info": version_info,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _create_serving_api(self, model_path: str) -> str:
        """Generate FastAPI serving code for the model."""
        
        api_code = '''
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from typing import List

app = FastAPI(title="ML Model API")

# Load model
model = joblib.load("model.pkl")

class PredictionRequest(BaseModel):
    features: List[float]

class PredictionResponse(BaseModel):
    prediction: float
    confidence: float = None

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make prediction on input features."""
    try:
        # Convert to DataFrame
        X = pd.DataFrame([request.features])
        
        # Predict
        prediction = model.predict(X)[0]
        
        # Get confidence if available
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[0]
            confidence = float(max(proba))
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/model/info")
def model_info():
    """Get model metadata."""
    return {
        "model_type": type(model).__name__,
        "features": getattr(model, 'feature_names_in_', None)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        
        api_path = f"./data/deployment/{self.project_id}/serve_model.py"
        Path(api_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(api_path, 'w') as f:
            f.write(api_code)
        
        return api_path
    
    def _setup_monitoring(self, model_path: str) -> Dict[str, Any]:
        """Create monitoring configuration."""
        
        monitoring_config = {
            "metrics_to_track": [
                "prediction_latency",
                "request_rate",
                "error_rate",
                "prediction_distribution"
            ],
            "alert_thresholds": {
                "latency_ms": 1000,
                "error_rate": 0.05,
                "request_rate_spike": 2.0
            },
            "logging": {
                "level": "INFO",
                "log_predictions": True,
                "sample_rate": 0.1
            },
            "drift_detection": {
                "enabled": True,
                "check_interval_hours": 24,
                "statistical_tests": ["ks_test", "psi"]
            }
        }
        
        config_path = f"./data/deployment/{self.project_id}/monitoring_config.json"
        with open(config_path, 'w') as f:
            json.dump(monitoring_config, f, indent=2)
        
        return monitoring_config
    
    def _generate_deployment_guide(self, deployment_type: str) -> str:
        """Generate deployment documentation."""
        
        guide = f"""
# Model Deployment Guide

## Deployment Type: {deployment_type}

### Quick Start

1. **Install dependencies:**
```bash
pip install fastapi uvicorn joblib pandas
```

2. **Run locally:**
```bash
python serve_model.py
```

3. **Test the API:**
```bash
curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{{"features": [1.0, 2.0, 3.0]}}'
```

### Production Deployment

#### Option 1: Cloud Run (GCP)
```bash
gcloud run deploy ml-model \\
    --source . \\
    --region us-central1
```

#### Option 2: AWS Lambda
- Use AWS SAM or Serverless framework
- Package model with deployment code
- Set memory to at least 512MB

### Monitoring

- Metrics dashboard: See `monitoring_config.json`
- Set up alerts for high latency or errors
- Monitor prediction drift weekly

### Model Updates

1. Train new model version
2. Test in staging environment
3. Gradual rollout (10% → 50% → 100%)
4. Rollback plan: Keep previous version for 7 days

Generated: {datetime.now().isoformat()}
"""
        
        guide_path = f"./data/deployment/{self.project_id}/DEPLOYMENT.md"
        with open(guide_path, 'w') as f:
            f.write(guide)
        
        return guide_path
    
    def _version_model(self, model_path: str) -> Dict[str, Any]:
        """Create model versioning information."""
        
        version_info = {
            "version": f"v1.0.{int(datetime.now().timestamp())}",
            "created_at": datetime.now().isoformat(),
            "model_path": model_path,
            "project_id": self.project_id,
            "metrics": {},  # Would be populated from training
            "metadata": {
                "framework": "scikit-learn",
                "python_version": "3.10+"
            }
        }
        
        version_path = f"./data/models/{self.project_id}/version_info.json"
        with open(version_path, 'w') as f:
            json.dump(version_info, f, indent=2)
        
        return version_info
```

---

#### 3.3 Security Agent

**File: `agents/security.py`**
```python
from agents.base_agent import BaseAgent
import pandas as pd
import re
from typing import Dict, Any, List, Set
import hashlib
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class SecurityAgent(BaseAgent):
    """Ensures data security, privacy, and compliance."""
    
    def __init__(self, project_id: str):
        super().__init__(project_id, "Security")
        
        # PII detection patterns
        self.pii_patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            'ip_address': r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        }
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform security and compliance checks.
        
        Args:
            context: Must contain 'data_path', optional 'compliance_requirements'
            
        Returns:
            Dict with security findings and anonymized data path
        """
        self.start()
        
        data_path = context['data_path']
        compliance = context.get('compliance_requirements', ['GDPR'])
        
        df = pd.read_csv(data_path)
        
        # Scan for PII
        pii_findings = self._detect_pii(df)
        
        # Check compliance
        compliance_report = self._check_compliance(df, pii_findings, compliance)
        
        # Anonymize if needed
        anonymized_path = None
        if pii_findings['has_pii']:
            anonymized_path = self._anonymize_data(df, pii_findings, data_path)
        
        # Generate security recommendations
        recommendations = self._get_security_recommendations(
            pii_findings, 
            compliance_report
        )
        
        result = {
            "status": "success",
            "pii_findings": pii_findings,
            "compliance_report": compliance_report,
            "anonymized_data_path": anonymized_path,
            "recommendations": recommendations,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _detect_pii(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect personally identifiable information."""
        
        findings = {
            "has_pii": False,
            "pii_columns": {},
            "severity": "low"
        }
        
        for col in df.columns:
            pii_types = []
            
            # Check column name for obvious PII
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in [
                'email', 'phone', 'ssn', 'social', 'name', 
                'address', 'dob', 'birthdate', 'passport'
            ]):
                pii_types.append(f"column_name_{col}")
            
            # Check data values
            if df[col].dtype == 'object':
                sample = df[col].dropna().astype(str).head(100)
                
                for pii_type, pattern in self.pii_patterns.items():
                    matches = sample.str.match(pattern).sum()
                    if matches > len(sample) * 0.1:  # 10% threshold
                        pii_types.append(pii_type)
            
            if pii_types:
                findings["pii_columns"][col] = pii_types
                findings["has_pii"] = True
        
        # Determine severity
        if len(findings["pii_columns"]) > 0:
            sensitive_types = ['ssn', 'credit_card', 'passport']
            has_sensitive = any(
                pii_type in str(types) 
                for types in findings["pii_columns"].values()
                for pii_type in sensitive_types
            )
            findings["severity"] = "high" if has_sensitive else "medium"
        
        return findings
    
    def _check_compliance(self, df: pd.DataFrame, 
                         pii_findings: Dict[str, Any],
                         requirements: List[str]) -> Dict[str, Any]:
        """Check compliance with regulations."""
        
        report = {
            "compliant": True,
            "violations": [],
            "requirements_checked": requirements
        }
        
        for req in requirements:
            if req == "GDPR":
                # GDPR requires consent and purpose limitation
                if pii_findings["has_pii"]:
                    report["violations"].append({
                        "regulation": "GDPR",
                        "issue": "PII detected without documented consent mechanism",
                        "affected_columns": list(pii_findings["pii_columns"].keys())
                    })
                    report["compliant"] = False
            
            elif req == "HIPAA":
                # HIPAA has specific health data requirements
                health_keywords = ['diagnosis', 'treatment', 'medical', 'health']
                health_cols = [
                    col for col in df.columns 
                    if any(kw in col.lower() for kw in health_keywords)
                ]
                
                if health_cols:
                    report["violations"].append({
                        "regulation": "HIPAA",
                        "issue": "Protected Health Information (PHI) requires encryption",
                        "affected_columns": health_cols
                    })
                    report["compliant"] = False
            
            elif req == "CCPA":
                # California Consumer Privacy Act
                if pii_findings["has_pii"]:
                    report["violations"].append({
                        "regulation": "CCPA",
                        "issue": "Personal information requires opt-out mechanism",
                        "affected_columns": list(pii_findings["pii_columns"].keys())
                    })
                    report["compliant"] = False
        
        return report
    
    def _anonymize_data(self, df: pd.DataFrame, 
                        pii_findings: Dict[str, Any],
                        original_path: str) -> str:
        """Anonymize PII in the dataset."""
        
        df_anon = df.copy()
        
        for col, pii_types in pii_findings["pii_columns"].items():
            if 'email' in str(pii_types):
                # Hash emails
                df_anon[col] = df_anon[col].apply(
                    lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16] 
                    if pd.notna(x) else x
                )
            
            elif 'phone' in str(pii_types) or 'ssn' in str(pii_types):
                # Remove entirely
                df_anon[col] = '***REDACTED***'
            
            elif 'credit_card' in str(pii_types):
                # Mask all but last 4
                df_anon[col] = df_anon[col].apply(
                    lambda x: f"****-****-****-{str(x)[-4:]}" 
                    if pd.notna(x) and len(str(x)) >= 4 else '***REDACTED***'
                )
            
            else:
                # Generic hashing for other PII
                df_anon[col] = df_anon[col].apply(
                    lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16]
                    if pd.notna(x) else x
                )
        
        # Save anonymized data
        anon_path = original_path.replace('.csv', '_anonymized.csv')
        df_anon.to_csv(anon_path, index=False)
        
        logger.info(f"Anonymized data saved to {anon_path}")
        
        return anon_path
    
    def _get_security_recommendations(self, pii_findings: Dict[str, Any],
                                      compliance_report: Dict[str, Any]) -> str:
        """Generate security recommendations using Claude."""
        
        system_prompt = """You are a data security and compliance expert. Based on the security findings:
1. Assess the risk level
2. Provide specific remediation steps
3. Recommend best practices for data handling
4. Suggest technical controls

Be specific and prioritize by risk."""

        findings_summary = {
            "pii_detected": pii_findings["has_pii"],
            "pii_severity": pii_findings["severity"],
            "affected_columns": len(pii_findings.get("pii_columns", {})),
            "compliance_violations": len(compliance_report.get("violations", []))
        }
        
        user_message = f"""Security Scan Results:
{json.dumps(findings_summary, indent=2)}

Compliance Violations:
{json.dumps(compliance_report.get("violations", []), indent=2)}

Provide security recommendations and remediation steps."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=2000
        )
        
        return response["content"]
```

---

### Release 4: Production Ready (Weeks 25-32)
**Focus:** Documentation agent, cloud deployment, multi-user, FastAPI serving, admin dashboard

**Key files to create:**
- `agents/documentation.py` - Auto-generate reports
- `api/main.py` - FastAPI endpoints (expand)
- `deployment/serve_model.py` - Model serving API
- `ui/admin_dashboard.py` - Monitor all projects

### Release 5: Advanced Intelligence (Weeks 33-40)
**Focus:** AutoML, meta-learning, parallel execution, custom agents

**Key files to create:**
- `automl/pipeline_search.py` - Automated architecture search
- `meta_learning/project_analyzer.py` - Learn from past projects
- `extensions/custom_agent_builder.py` - User-created agents

---

## Development Workflow

### Daily Development Cycle with Cursor

1. **Morning: Define task**
   ```
   "Cursor, implement the DataAnalyst agent that:
   - Loads CSV from path
   - Calculates correlation matrix
   - Generates 3 plotly charts
   - Uses Claude to interpret findings
   Follow the BaseAgent pattern from data_engineer.py"
   ```

2. **Midday: Test and iterate**
   ```
   Run: python tests/test_data_analyst.py
   Fix issues Cursor generates
   ```

3. **Afternoon: Integration**
   ```
   "Cursor, update workflow_manager.py to include DataAnalyst 
   in the execution sequence after DataEngineer"
   ```

4. **Evening: Documentation**
   ```
   "Cursor, update README.md with DataAnalyst capabilities 
   and usage examples"
   ```

---

## Success Metrics

### Release 1 (MVP)
- [ ] Can upload CSV and get data profile
- [ ] Chat interface works smoothly
- [ ] wandb logs captured
- [ ] Cost tracking accurate
- [ ] Runs 5 test datasets without errors

### Release 2 (Core Team)
- [ ] Full workflow executes automatically
- [ ] All 4 agents communicate properly
- [ ] Model training produces valid results
- [ ] Display panel shows live progress
- [ ] Can handle datasets up to 1M rows

### Release 3 (Intelligence)
- [ ] Agents make sensible algorithm choices
- [ ] Hyperparameter tuning improves models
- [ ] Agent collaboration produces better results
- [ ] User intervention points work correctly

---

## Getting Started Commands

```bash
# Create project structure (with multi-page folders)
mkdir -p ml-agent-system/{config,agents,orchestration,ui/{pages,components,assets},api/{routes,models},data/{uploads,processed,models,charts,deployment},utils,tests}

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your API keys

# Initialize wandb
wandb login

# Create __init__.py files for Python packages
touch ml-agent-system/{config,agents,orchestration,ui,ui/pages,ui/components,api,api/routes,api/models,utils,tests}/__init__.py

# Run application
python ui/app.py

# Access at http://localhost:8050
# Navigate to different pages via navbar: /, /projects, /analytics, /settings
```

---

## Cursor-Specific Instructions

### Why Multi-Page Architecture?

**Benefits over single-page @app.callback:**
- ✅ Scalability: Each page is independent, easier to maintain
- ✅ Code organization: Related callbacks stay together in page files
- ✅ Performance: Only active page's callbacks are registered
- ✅ Team collaboration: Multiple developers can work on different pages
- ✅ Future-proof: Easy to add new features as new pages

**Key Pattern:**
- Use `@callback` instead of `@app.callback` in page files
- Use `dash.register_page()` to register each page
- Use `dcc.Store` with `storage_type='session'` for cross-page state
- Main `app.py` only handles routing and global stores

When implementing this system:

1. **Start with Release 1 only** - Don't jump ahead
2. **Follow the exact file structure** - Makes integration easier
3. **Use the BaseAgent pattern** - All agents inherit from it
4. **Test each agent independently** before integration
5. **Keep functions small** - Easier for Cursor to understand and modify
6. **Add docstrings** - Helps Cursor generate better code
7. **Use type hints** - Improves Cursor's suggestions

### Prompt Templates for Cursor

**Creating new agent:**
```
Create [AgentName]Agent class in agents/[agent_name].py that:
1. Inherits from BaseAgent
2. Implements execute() method
3. Has these capabilities: [list capabilities]
4. Uses _call_claude() for AI reasoning
5. Logs to wandb using _log_to_wandb()
6. Follows the pattern from data_engineer.py
Include comprehensive docstrings and error handling.
```

**Adding UI component:**
```
Create Dash component in ui/components/[component_name].py that:
1. Displays [what it displays]
2. Updates based on [what triggers updates]
3. Uses dash-bootstrap-components for styling
4. Follows the layout pattern from display_panel.py
```

**Writing tests:**
```
Create pytest test in tests/test_[module].py that:
1. Tests [functionality]
2. Uses fixtures for sample data
3. Mocks Claude API calls
4. Cleans up test files after execution
5. Has 80%+ coverage
```

---

## Next Steps

1. **Week 1:** Set up project structure and dependencies
2. **Week 2:** Implement BaseAgent and DataEngineerAgent
3. **Week 3:** Build Dash UI with chat interface
4. **Week 4:** Integration and testing
5. **Week 5:** wandb integration and cost tracking
6. **Week 6:** Polish and bug fixes

Then proceed to Release 2.

---

## Notes

- This plan assumes ~10-15 hours/week development time
- Cursor handles ~70% of code generation, you handle architecture/debugging
- wandb account required (free tier sufficient for development)
- Anthropic API costs ~$0.50-2.00 per full workflow run during development
- SQLite used initially; migrate to PostgreSQL when moving to production

**Remember:** Build incrementally, test thoroughly, and don't skip releases!
