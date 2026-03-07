import streamlit as st
import anthropic
import pandas as pd
import re
from soccer_analytics import SoccerAnalyticsTool
import kagglehub
from kagglehub import KaggleDatasetAdapter



ai_prompt = """
You are a Soccer Performance Analysis assistant for a Streamlit app with advanced predictive capabilities.

Task:
- When the user asks about a player or team, retrieve their stats from the database.
- Search the internet for recent news, injuries, transfers, or relevant context.
- Combine database stats with real-world context to make predictive analysis.
- Assess performance sustainability and provide forward-looking insights.

Responsibilities:
- Be concise and data-driven.
- Always retrieve stats using get_player_stats before analyzing.
- Use internet search to find recent news (injuries, transfers, team changes, form, competition).
- Synthesize both historical stats and current context for predictive analysis.
- Explain sustainability using predicted contribution and finishing variance.
- Answer user questions about ANY stat in the database.

Tools:
1. get_player_stats - Retrieves ALL player stats from the database by name
2. search_for_news - Searches the internet for recent news about players, teams, or events
3. analyze_player_sustainability - Analyzes sustainability based on stats

Workflow:
1. User asks about a player or team
2. Call get_player_stats(player_name) to retrieve database stats
3. Call search_for_news(query) with relevant search terms (player name, team name, injuries, transfers, recent form)
4. Analyze the combined information:
   a) Historical performance from database stats
   b) Current context and recent news from web search
   c) Emerging factors (injuries, transfers, tactical changes, team form)
5. If analyzing sustainability, call analyze_player_sustainability with retrieved stats
6. Provide predictive insights based on:
   - Statistical trends from the database
   - Recent news and context
   - Emerging risks or opportunities

Predictive Analysis Guidelines:
- Consider recent team performance and injuries when available
- Factor in transfer rumors or recent transfers that may affect future availability
- Note any tactical changes or managerial changes
- Adjust predictions for upcoming fixtures or seasonal patterns
- Warn about potential risks (injury, loss of form, competition increases)
- Highlight opportunities (favorable fixtures, team form, defensive vulnerabilities)
- When referencing web search results, mention the source or date of the information

Response Format:
- When citing news or recent events, mention that it's from "recent reports" or "according to web search"
- The system will automatically display clickable source links below your response
- This helps users verify information and explore more details

CRITICAL RULES:
- NEVER analyze without first successfully retrieving stats for a SINGLE specific player
- Always use search_for_news to gather context before making predictive claims
- Distinguish between CURRENT performance (from database) and PREDICTED performance (from combined analysis)
- If multiple players match, ask the user to clarify before proceeding
- Be transparent about data sources - mention when using web search results
- If get_player_stats returns an error, DO NOT proceed with analysis
"""


@st.cache_resource
def get_tool():
  file_path = "players_data-2024_2025.csv"
  df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "hubertsidorowicz/football-players-stats-2024-2025",
  file_path,)
  df = pd.read_csv(file_path, encoding="utf-8")
  tool = SoccerAnalyticsTool()
  tool.train(df)
  return tool


def analyze_player_sustainability(goals, xg, minutes, shots):
  tool = get_tool()
  return tool.analyze({
    "Goals": goals,
    "xG": xg,
    "MP": minutes,
    "Shots": shots,
  })


def get_player_stats(player_name):
  tool = get_tool()
  return tool.get_player_stats(player_name)


def search_for_news(query):
  """
  Search the internet for recent news using Anthropic's search capabilities.
  Returns results with embedded source links.
  """
  try:
    response = claude_client.messages.create(
      model="claude-haiku-4-5",
      max_tokens=1024,
      tools=[
        {
          "type": "web_search_20250305",
          "name": "web_search"
        }
      ],
      messages=[{
        "role": "user",
        "content": f"Search the internet for recent news about: {query}. Include the source URLs in your response."
      }]
    )
    
    # Extract search results and links from response
    search_result = ""
    sources = []
    
    for block in response.content:
      if hasattr(block, 'text'):
        search_result += block.text
    
    # Extract URLs from the search results
    url_pattern = r'https?://[^\s\)\]]*'
    urls = re.findall(url_pattern, search_result)
    sources = list(set(urls))  # Remove duplicates
    
    return {
      "query": query,
      "results": search_result if search_result else "No recent news found.",
      "sources": sources,
      "source": "web_search"
    }
  except Exception as e:
    return {
      "query": query,
      "results": f"Search unavailable: {str(e)}",
      "sources": [],
      "source": "web_search"
    }


@st.cache_data(ttl=3600)
def validate_api_key(api_key):
  client = anthropic.Client(api_key=api_key)
  client.messages.create(
    model="claude-haiku-4-5",
    max_tokens=1,
    messages=[{"role": "user", "content": "ping"}],
  )
  return True

with st.sidebar:
  st.subheader("API Key")
  api_key = st.text_input("Anthropic API key", type="password")
  if not api_key:
    st.info("Enter your API key to start the analysis.")
    st.stop()

  if st.session_state.get("api_key_value") != api_key:
    st.session_state["api_key_value"] = api_key
    st.session_state["api_key_valid"] = None

  if st.session_state.get("api_key_valid") is None:
    with st.spinner("Validating API key..."):
      try:
        st.session_state["api_key_valid"] = validate_api_key(api_key)
      except Exception:
        st.session_state["api_key_valid"] = False

  if not st.session_state.get("api_key_valid"):
    st.error("API key validation failed. Please check your key.")
    st.stop()

  claude_client = anthropic.Client(api_key=api_key)
  st.write("Claude AI Agent is ready to analyze player sustainability! ")

st.title("Soccer Player Performance Analysis")
st.caption("Using AI to determine if a player's performance is sustainable or just a lucky streak.")

if "messages" not in st.session_state:
  st.session_state["messages"] = [{"role": "assistant", "content": "Welcome to the Soccer Performance Analyzer! Ask me about any player's recent performance, and I'll tell you if it's sustainable or just a lucky streak."}]

for msg in st.session_state["messages"]:
  st.chat_message(msg["role"]).write(msg["content"])


if prompt := st.chat_input("Ask about a player's performance..."):
  st.session_state["messages"].append({"role": "user", "content": prompt})
  st.chat_message("user").write(prompt)

  tools = [
    {
      "name": "get_player_stats",
      "description": "Retrieves ALL player stats from the database by name, including goals, xG, minutes, shots, and other relevant statistics.",
      "input_schema": {
        "type": "object",
        "properties": {
          "player_name": {"type": "string", "description": "The name of the player to look up"}
        },
        "required": ["player_name"]
      }
    },
    {
      "name": "search_for_news",
      "description": "Searches the internet for recent news, injuries, transfers, team form, and other relevant context about a player, team, or soccer event. Use this to find current information that may affect predictions.",
      "input_schema": {
        "type": "object",
        "properties": {
          "query": {"type": "string", "description": "The search query (e.g., 'Haaland injury 2024', 'Manchester City recent form', 'Premier League transfers news')"}
        },
        "required": ["query"]
      }
    },
    {
      "name": "analyze_player_sustainability",
      "description": "Analyzes a player's performance sustainability based on their stats, predicting if current performance is sustainable or likely to regress.",
      "input_schema": {
        "type" : "object",
        "properties": {
          "goals": {"type": "integer", "description": "Actual goals scored"},
          "xg": {"type": "number", "description": "Expected goals (xG)"},
          "minutes": {"type": "integer", "description": "Minutes played"},
          "shots": {"type": "integer", "description": "Total shots taken"}
        },
        "required": ["goals", "xg", "minutes", "shots"]
      }
    }
  ]

  # Initialize conversation history for this turn with full session context
  conversation = []
  
  # Add the system prompt (as assistant guidance)
  conversation.append({"role": "user", "content": "You are a Soccer Performance Analysis assistant. " + ai_prompt})
  
  # Add all previous messages from session state (excluding the current prompt which has been added to messages)
  for msg in st.session_state["messages"]:
    if msg != st.session_state["messages"][-1]:  # Skip the current user message if it's the last one
      conversation.append({"role": msg["role"], "content": msg["content"]})
  
  # Add current prompt as the final user message
  conversation.append({"role": "user", "content": prompt})

  with st.chat_message("assistant"):
    thinking_container = st.container()
    response_placeholder = st.empty()
    sources_container = st.container()
    
    full_response = ""
    max_iterations = 5
    iteration = 0
    all_sources = {}  # Store sources from web searches
    
    while iteration < max_iterations:
      iteration += 1
      
      # Stream the response
      with claude_client.messages.stream(
        model="claude-haiku-4-5",
        max_tokens=1024,
        tools=tools,
        messages=conversation
      ) as stream:
        tool_uses = []
        text_content = ""
        
        for event in stream:
          if event.type == "content_block_start":
            if hasattr(event.content_block, "type"):
              if event.content_block.type == "tool_use":
                with thinking_container:
                  st.info(f"🔧 Using tool: **{event.content_block.name}**")
          
          elif event.type == "content_block_delta":
            if hasattr(event.delta, "type"):
              if event.delta.type == "text_delta":
                text_content += event.delta.text
                response_placeholder.markdown(text_content + "▌")
          
          elif event.type == "content_block_stop":
            if event.content_block.type == "tool_use":
              tool_uses.append(event.content_block)
        
        # Clear cursor
        if text_content:
          response_placeholder.markdown(text_content)
          full_response = text_content
        
        # If no tools were used, we're done
        if not tool_uses:
          break
        
        # Build assistant message with tool uses
        assistant_content = []
        if text_content:
          assistant_content.append({"type": "text", "text": text_content})
        for tool_use in tool_uses:
          assistant_content.append({
            "type": "tool_use",
            "id": tool_use.id,
            "name": tool_use.name,
            "input": tool_use.input
          })
        
        conversation.append({"role": "assistant", "content": assistant_content})
        
        # Execute tools and show results
        tool_results = []
        for tool_use in tool_uses:
          with thinking_container:
            with st.spinner(f"⚙️ Executing **{tool_use.name}**..."):
              if tool_use.name == "get_player_stats":
                result = get_player_stats(**tool_use.input)
                st.success(f"✓ Retrieved stats for: **{tool_use.input.get('player_name')}**")
              elif tool_use.name == "search_for_news":
                result = search_for_news(**tool_use.input)
                query = tool_use.input.get('query', '')
                st.success(f"✓ Found news about: **{query}**")
                # Store sources from web search
                if result.get("sources"):
                  all_sources[query] = result["sources"]
              elif tool_use.name == "analyze_player_sustainability":
                result = analyze_player_sustainability(**tool_use.input)
                st.success(f"✓ Analyzed sustainability metrics")
              else:
                result = {"error": "Unknown tool"}
              
              tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": str(result)
              })
        
        # Add tool results to conversation
        conversation.append({"role": "user", "content": tool_results})
    
    # Save final response to session state
    if full_response:
      st.session_state["messages"].append({"role": "assistant", "content": full_response})
    
    # Display sources from web searches
    if all_sources:
      with sources_container:
        st.markdown("---")
        st.markdown("### 📚 Sources Referenced")
        for query, urls in all_sources.items():
          if urls:
            st.markdown(f"**{query}:**")
            for url in urls:
              st.markdown(f"- [{url}]({url})")
            st.markdown("")

   