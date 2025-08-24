import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.config import Config
from core.rag import FlightChatbot

# Page config
st.set_page_config(
    page_title=f"{Config.APP_NAME} - Chatbot",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Flight Scheduling Assistant")

# Show configuration status
if Config.OPENAI_API_KEY:
    st.success("🤖 OpenAI integration enabled - Enhanced responses available!")
else:
    st.warning("⚠️ OpenAI API key not configured - Using rule-based responses")

st.markdown("""
I'm your intelligent flight data assistant! I analyze your actual flight data to provide insights and recommendations.

**Just ask me naturally about your flights!** For example:
- "What time should I schedule my Mumbai to Delhi flight?"
- "Which airlines have the best on-time performance?" 
- "Show me the busiest hours at the airport"
- "Are there any delay patterns I should know about?"
- "How's the traffic between 8 AM and 10 AM?"

I'll analyze your data and give you specific, actionable insights!
""")

# Load all available data tables for the chatbot
@st.cache_data
def load_all_tables():
    """Load all processed data tables for the chatbot."""
    tables = {}
    
    data_dir = project_root / "data" / "processed"
    
    # Look for various processed data files
    data_files = [
        "live_processed_data.csv",
        "processed_flight_data.csv", 
        "flights_processed.parquet"
    ]
    
    for file_name in data_files:
        file_path = data_dir / file_name
        if file_path.exists():
            try:
                if file_name.endswith('.parquet'):
                    tables['processed_data'] = pd.read_parquet(file_path)
                else:
                    tables['processed_data'] = pd.read_csv(file_path)
                break  # Use the first available file
            except Exception as e:
                st.warning(f"Could not load {file_name}: {str(e)}")
    
    # Analytics tables
    for file_name in ['best_windows.csv', 'avoid_windows.csv', 'risk_scores.csv', 
                     'tuner_results.csv', 'top_spreaders.csv']:
        file_path = data_dir / file_name
        if file_path.exists():
            table_name = file_name.replace('.csv', '')
            tables[table_name] = pd.read_csv(file_path)
    
    # Try to get tables from session state as fallback
    session_tables = ['best_windows', 'avoid_windows', 'risk_scores', 'tuner_results', 
                     'top_spreaders', 'slot_analysis', 'analytics_summary']
    
    for table_name in session_tables:
        if table_name in st.session_state and table_name not in tables:
            tables[table_name] = st.session_state[table_name]
    
    return tables

# Initialize chatbot
if 'chatbot' not in st.session_state:
    tables = load_all_tables()
    st.session_state.chatbot = FlightChatbot(tables, use_openai=bool(Config.OPENAI_API_KEY))
    st.session_state.chat_history = []

# Refresh data button
if st.sidebar.button("🔄 Refresh Data"):
    tables = load_all_tables()
    st.session_state.chatbot.update_tables(tables)
    st.sidebar.success("Data refreshed!")

# Show available data
with st.sidebar.expander("Available Data"):
    tables = st.session_state.chatbot.tables
    for table_name, table_df in tables.items():
        if isinstance(table_df, pd.DataFrame):
            st.write(f"✅ **{table_name}**: {len(table_df)} records")
        else:
            st.write(f"ℹ️ **{table_name}**: {type(table_df).__name__}")

# Example queries
st.sidebar.header("💡 Try These Questions")
example_queries = [
    "What time should I schedule flights to minimize delays?",
    "Which hours have the highest traffic?", 
    "How reliable is Air India compared to IndiGo?",
    "What's the average delay in the morning vs evening?",
    "Which route has the most delays: Mumbai-Delhi or Delhi-Mumbai?",
    "Are there any patterns in weekend vs weekday delays?",
    "Show me the overall performance statistics",
    "What time slots should I avoid for departures?"
]

for i, query in enumerate(example_queries):
    if st.sidebar.button(f"� {query}", key=f"example_{i}"):
        st.session_state.current_query = query

# Chat interface
st.header("Ask Your Question")

# Query input
query_input = st.text_input(
    "Your question:",
    value=st.session_state.get('current_query', ''),
    placeholder="e.g., What's the best time to fly from Mumbai to Delhi?",
    key="query_input"
)

# Clear current query after displaying
if 'current_query' in st.session_state:
    del st.session_state.current_query

col1, col2 = st.columns([3, 1])

with col1:
    if st.button("🚀 Ask", type="primary") or query_input:
        if query_input.strip():
            # Add to chat history
            st.session_state.chat_history.append({
                'type': 'user',
                'content': query_input,
                'timestamp': pd.Timestamp.now()
            })
            
            # Get response from chatbot
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chatbot.answer_query(query_input)
                    
                    # Add response to chat history
                    st.session_state.chat_history.append({
                        'type': 'assistant',
                        'content': response,
                        'timestamp': pd.Timestamp.now()
                    })
                    
                except Exception as e:
                    error_response = f"I encountered an error while processing your question: {str(e)}. Please try rephrasing your question or check if the required data is available."
                    st.session_state.chat_history.append({
                        'type': 'assistant',
                        'content': error_response,
                        'timestamp': pd.Timestamp.now()
                    })

with col2:
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Display chat history
st.header("Conversation")

if st.session_state.chat_history:
    # Reverse to show newest first, but process in original order for context
    for i, message in enumerate(reversed(st.session_state.chat_history)):
        
        if message['type'] == 'user':
            # User message
            with st.container():
                st.markdown(f"""
                <div style="
                    background-color: #E3F2FD;
                    padding: 15px;
                    border-radius: 10px;
                    margin: 10px 0;
                    border-left: 4px solid #2196F3;
                ">
                    <strong>🧑‍💼 You asked:</strong><br>
                    {message['content']}
                    <br><small style="color: #666;">
                        {message['timestamp'].strftime('%H:%M:%S')}
                    </small>
                </div>
                """, unsafe_allow_html=True)
        
        else:
            # Assistant message
            with st.container():
                st.markdown(f"""
                <div style="
                    background-color: #F3E5F5;
                    padding: 15px;
                    border-radius: 10px;
                    margin: 10px 0;
                    border-left: 4px solid #9C27B0;
                ">
                    <strong>🤖 Flight Assistant:</strong><br>
                """, unsafe_allow_html=True)
                
                # Display response with proper formatting
                response_lines = message['content'].split('\\n')
                for line in response_lines:
                    if line.strip():
                        if line.startswith('•'):
                            st.markdown(f"  {line}")
                        else:
                            st.markdown(line)
                
                st.markdown(f"""
                    <br><small style="color: #666;">
                        {message['timestamp'].strftime('%H:%M:%S')}
                    </small>
                </div>
                """, unsafe_allow_html=True)

else:
    st.info("👋 Welcome! Ask me anything about your flight data. Try one of the example questions from the sidebar.")

# Quick stats panel
if st.session_state.chatbot.tables:
    st.header("Quick Data Overview")
    
    tables = st.session_state.chatbot.tables
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'processed_data' in tables:
            df = tables['processed_data']
            st.metric("Total Flights", len(df))
            
            if 'dep_delay_min' in df.columns:
                avg_delay = df['dep_delay_min'].mean()
                st.metric("Average Delay", f"{avg_delay:.1f} min")
    
    with col2:
        if 'risk_scores' in tables:
            risk_df = tables['risk_scores']
            high_risk = (risk_df['delay_probability'] > 0.7).sum()
            st.metric("High Risk Flights", high_risk)
        
        if 'processed_data' in tables and 'route' in tables['processed_data'].columns:
            unique_routes = tables['processed_data']['route'].nunique()
            st.metric("Unique Routes", unique_routes)
    
    with col3:
        if 'top_spreaders' in tables:
            spreaders_df = tables['top_spreaders']
            st.metric("Top Impact Flights", len(spreaders_df))
        
        if 'tuner_results' in tables:
            tuner_df = tables['tuner_results']
            successful = tuner_df['success'].sum() if 'success' in tuner_df.columns else 0
            st.metric("Optimized Flights", successful)

# Help section
with st.expander("💡 How to Ask Better Questions"):
    st.markdown("""
    **Question Types I Understand:**
    
    **🕐 Time-based Questions:**
    - "What's the best time to fly from BOM to DEL?"
    - "Which hours should I avoid?"
    - "When is the peak congestion?"
    
    **✈️ Flight-specific Questions:**
    - "Will flight AI123 be delayed?"
    - "Should I move flight 6E456 by 20 minutes?"
    - "What's the risk for flight UK789?"
    
    **📊 General Analysis:**
    - "Show me delay statistics"
    - "Which airline has the most delays?"
    - "What's the busiest route?"
    
    **🔗 Impact Analysis:**
    - "Which flights cause the most disruption?"
    - "Show me cascading delays"
    - "What are the top spreader flights?"
    
    **💡 Tips for Better Results:**
    - Be specific about flight numbers (AI123, 6E456)
    - Mention routes clearly (BOM-DEL, Mumbai to Delhi)
    - Use standard time formats (07:00, 7 AM)
    - Ask follow-up questions for more details
    """)

# Data quality indicator
st.sidebar.header("Data Status")

data_quality = {}
required_tables = ['processed_data', 'risk_scores', 'best_windows', 'avoid_windows']

for table in required_tables:
    if table in st.session_state.chatbot.tables:
        data_quality[table] = "✅ Available"
    else:
        data_quality[table] = "❌ Missing"

for table, status in data_quality.items():
    st.sidebar.write(f"**{table.replace('_', ' ').title()}**: {status}")

if all("✅" in status for status in data_quality.values()):
    st.sidebar.success("All data available for comprehensive analysis!")
else:
    st.sidebar.warning("Some data missing. Process data on other pages for full functionality.")

# Export chat history
if st.session_state.chat_history:
    if st.sidebar.button("📥 Export Chat"):
        # Convert chat history to text
        chat_text = "Flight Scheduling Assistant - Chat History\\n"
        chat_text += "=" * 50 + "\\n\\n"
        
        for message in st.session_state.chat_history:
            if message['type'] == 'user':
                chat_text += f"USER ({message['timestamp']}):\\n{message['content']}\\n\\n"
            else:
                chat_text += f"ASSISTANT ({message['timestamp']}):\\n{message['content']}\\n\\n"
        
        # Download
        st.sidebar.download_button(
            label="Download Chat History",
            data=chat_text,
            file_name="flight_chat_history.txt",
            mime="text/plain"
        )

# Debug information
if st.sidebar.checkbox("Show Debug Info"):
    st.sidebar.subheader("Debug Information")
    st.sidebar.write(f"Chat History Length: {len(st.session_state.chat_history)}")
    st.sidebar.write(f"Available Tables: {list(st.session_state.chatbot.tables.keys())}")
    
    if st.session_state.chatbot.tables:
        st.sidebar.write("Table Sizes:")
        for name, table in st.session_state.chatbot.tables.items():
            if isinstance(table, pd.DataFrame):
                st.sidebar.write(f"  {name}: {len(table)} rows")
            else:
                st.sidebar.write(f"  {name}: {type(table).__name__}")
