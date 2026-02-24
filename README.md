# ⚽ Soccer Player Performance Analysis

An AI-powered Streamlit application that analyzes soccer player performance sustainability using machine learning and real-world context from web search. Determine whether a player's performance is sustainable or just a lucky streak.

## 🎯 Overview

This project combines historical player statistics with real-time context to predict performance sustainability. Using Claude AI as an intelligent agent, it:

- **Retrieves comprehensive player statistics** from a 2024-2025 soccer dataset
- **Searches the web** for recent news, injuries, transfers, and tactical changes
- **Analyzes performance sustainability** using machine learning predictions
- **Synthesizes data and context** to provide forward-looking insights
- **Supports multi-turn conversations** with intelligent agent reasoning

## ✨ Features

- 🤖 **AI Agent Interface**: Claude AI orchestrates tool calls to gather data and provide analysis
- 📊 **Predictive Analytics**: Machine learning model predicts sustainable goal output based on xG (expected goals)
- 🌐 **Web Search Integration**: Real-time internet searches for player news and context
- 💬 **Conversational UI**: Multi-turn chat interface with streaming responses
- 📈 **Performance Metrics**: Per-90 statistics, efficiency ratios, and sustainability classifications
- 🔍 **Player Disambiguation**: Handles multiple player matches with intelligent clarification

## 🛠️ Technologies & Techniques

### Backend
- **Python 3.14.3**: Core programming language
- **scikit-learn**: Machine learning (LinearRegression model)
- **Pandas**: Data cleaning and manipulation
- **Anthropic Claude Haiku 4.5**: AI agent with tool-calling capabilities
- **web_search_20250305**: Web search tool for real-time information

### Frontend
- **Streamlit**: Interactive web UI framework
- **Session State Management**: Persistent conversation history across reruns

### Machine Learning Approach
- **Feature Engineering**: Per-90 statistics (xG/90, G/90, Shots/90, Goals → xG efficiency)
- **Predictive Model**: LinearRegression trained on xG_p90 → G_p90 relationship
- **Sustainability Classification**: 
  - **Overperforming**: Actual goals exceed predicted goals
  - **Underperforming**: Actual goals below predicted goals
  - **Sustainable**: Performance within expected range

### Data Pipeline
1. **Data Cleaning**: Rename FBref columns, filter players with 450+ minutes
2. **Feature Extraction**: Calculate per-90 metrics and efficiency ratios
3. **Model Training**: Linear regression on expected vs. actual goals
4. **Inference**: Predict sustainable performance and classify trends

## 📋 Requirements

- Python 3.14.3+
- Anthropic API key (for Claude access)
- Internet connection (for web search functionality)

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/soccer-analytics-proj.git
cd soccer-analytics-proj
```

### 2. Create Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

Or manually install:
```bash
pip install streamlit anthropic pandas scikit-learn
```

### 4. Set Up API Key
Get your Anthropic API key from [console.anthropic.com](https://console.anthropic.com)

## 📖 Usage

### Starting the Application
```bash
streamlit run source.py
```

The app will open in your browser at `http://localhost:8501`

### Using the Interface

1. **Enter Your API Key**: Paste your Anthropic API key in the sidebar
2. **Ask About a Player**: Type a player's name in the chat input
3. **View Analysis**: The AI agent will:
   - Retrieve player statistics from the database
   - Search for recent news (injuries, transfers, team form)
   - Analyze performance sustainability
   - Provide predictive insights

### Example Queries
- "Is Erling Haaland's performance sustainable?"
- "Tell me about Vinicius Jr's goal-scoring consistency"
- "What's the outlook for Jude Bellingham?"

## 📁 Project Structure

```
soccer-analytics-proj/
├── source.py                    # Main Streamlit application
├── soccer_analytics.py          # Core ML module with SoccerAnalyticsTool
├── clean-train-prepare.py       # Data pipeline script
├── players_data-2024_2025.csv   # FBref player statistics dataset
├── players_data_light-2024_2025.csv  # Lightweight dataset version
└── README.md                    # This file
```

## 🔧 Key Components

### `SoccerAnalyticsTool` (soccer_analytics.py)
The core engine that handles:
- **Data cleaning**: Standardizes column names, filters by minimum minutes
- **Training**: Fits LinearRegression model on historical data
- **Analysis**: Predicts sustainable performance and classifies trends
- **Player lookup**: Retrieves stats with disambiguation support

### Tool Functions (source.py)
- `get_player_stats(player_name)`: Retrieves all available player statistics
- `search_for_news(query)`: Searches internet for recent player news
- `analyze_player_sustainability(goals, xg, minutes, shots)`: ML-based performance analysis

### AI Prompt Strategy
The Claude agent uses a structured workflow:
1. Accept user query about player/team
2. Call `get_player_stats()` to get database statistics
3. Call `search_for_news()` with relevant search terms
4. Call `analyze_player_sustainability()` if data warrants
5. Synthesize findings into predictive insights

## 📊 Data Source

The project uses FBref (Football Reference) player statistics including:
- **Offensive Metrics**: Goals, Assists, Expected Goals (xG), Shots
- **Playing Time**: Minutes played, matches, starts
- **Possession**: Carries, receiving, progressive actions
- **Defense**: Tackles, interceptions, clearances
- **Advanced Metrics**: Efficiency ratios, per-90 statistics

Players are filtered to include those with 450+ minutes of play for statistical significance.

## 🎓 Model Details

### Linear Regression Model
- **Input Features**: xG_p90 (expected goals per 90 minutes), shots_p90
- **Target Variable**: G_p90 (actual goals per 90 minutes)
- **Purpose**: Predict what goal output "should be" based on expected goals
- **Interpretation**: Overperformers consistently exceed xG; underperformers fall short

### Per-90 Normalization
All metrics are normalized to per-90 minutes for fair comparison across:
- Different playing time
- Various competitions
- Injury/rotation situations

## 🔐 Security

- API key is validated on entry and cached for 1 hour
- Sensitive credentials are handled via Streamlit's secure input
- Web searches use Anthropic's official web_search tool


## 📝 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | latest | Web UI framework |
| anthropic | latest | Claude AI API client |
| pandas | latest | Data manipulation |
| scikit-learn | latest | Machine learning |
| numpy | latest | Numerical computing (implicit) |


