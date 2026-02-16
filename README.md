# ML Multi-Agent System - Release 1

An intelligent multi-agent ML system where specialist AI agents collaborate to automate machine learning workflows.

## Quick Start

```bash
# 1. Activate virtual environment
source venv/bin/activate

# 2. Set your API key in .env
ANTHROPIC_API_KEY=sk-ant-your-key-here

# 3. Run the application
python -m ui.app

# 4. Open http://localhost:8050
```

## Release 1 Features

### Data Engineer Agent
Automated data profiling with **DAMA UK Quality Assessment** across six dimensions:

| Dimension | Description |
|-----------|-------------|
| **Completeness** | Missing values, empty cells analysis |
| **Uniqueness** | Duplicate detection, key column identification |
| **Consistency** | Date order, value contradictions, case inconsistencies |
| **Timeliness** | Data recency, stale column detection |
| **Validity** | Format validation (email, phone, dates), range checks |
| **Accuracy** | Impossible values, statistical anomalies |

### Dash UI
- **Chat Interface** - Upload CSV files and interact with agents
- **Display Panel** - Four tabs:
  - Project Summary (dataset info, quality score, cost)
  - Data Profile (column types, missing values)
  - Quality Assessment (DAMA UK dimension scores)
  - Agent Logs (execution history)

### Integrations
- **Claude API** - AI-powered analysis and recommendations
- **Weights & Biases** - Experiment tracking and logging
- **Cost Tracking** - Per-request API cost monitoring

## Project Structure

```
ml-agent-system/
├── agents/
│   ├── base_agent.py       # Abstract base with Claude/wandb integration
│   └── data_engineer.py    # Data profiling + DAMA UK quality assessment
├── config/
│   └── settings.py         # Environment configuration
├── ui/
│   ├── app.py              # Multi-page Dash application
│   └── pages/
│       ├── home.py         # Main chat + display interface
│       ├── projects.py     # Project management (placeholder)
│       ├── analytics.py    # Analytics dashboard (placeholder)
│       └── settings.py     # Settings page (placeholder)
├── utils/
│   └── logger.py           # Logging utilities
├── tests/
│   └── test_release_1.py   # Unit tests
├── data/
│   └── uploads/            # Uploaded CSV files
├── requirements.txt
└── .env                    # API keys (not committed)
```

## Configuration

Create `.env` from template:
```bash
cp .env.example .env
```

Required variables:
```
ANTHROPIC_API_KEY=your_key    # Required
WANDB_API_KEY=your_key        # Optional
```

## API Cost Estimates

| Operation | Approximate Cost |
|-----------|-----------------|
| Data profile (small CSV) | $0.01 - $0.03 |
| Data profile (large CSV) | $0.03 - $0.10 |

## Running Tests

```bash
pytest tests/test_release_1.py -v
```

## Next Releases

- **Release 2**: Lead Architect, Data Analyst, ML Engineer agents
- **Release 3**: Visualization, Research Scientist, Security agents
- **Release 4**: MLOps, Documentation agents, production deployment
- **Release 5**: AutoML, meta-learning, custom agents
