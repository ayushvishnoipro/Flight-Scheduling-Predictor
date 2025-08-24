# TASK: Implement answer_query with simple routing:
# If "best time" and a route mentioned -> query best_windows table for that route.
# If "avoid" and a time window -> query avoid_windows table.
# If "move" or "shift" and a flight_id + minutes -> call tuner and format the result.
# Fallback: explain what data is needed.

import pandas as pd
import re
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime

from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FlightChatbot:
    """RAG-based chatbot for flight scheduling queries."""
    
    def __init__(self, tables: Dict[str, pd.DataFrame] = None, use_openai: bool = True):
        """
        Initialize chatbot with processed data tables.
        
        Args:
            tables: Dictionary of DataFrames with processed flight data
            use_openai: Whether to use OpenAI for enhanced responses
        """
        self.tables = tables or {}
        self.available_tables = list(self.tables.keys())
        self.use_openai = use_openai and bool(Config.OPENAI_API_KEY)
        self.openai_client = None
        
        if self.use_openai:
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)
                self.openai_config = Config.get_openai_config()
                logger.info("OpenAI integration enabled")
            except ImportError:
                logger.warning("OpenAI package not available, falling back to rule-based responses")
                self.use_openai = False
            except Exception as e:
                logger.warning(f"OpenAI initialization failed: {e}")
                self.use_openai = False
        else:
            logger.info("Using rule-based responses (OpenAI disabled or no API key)")
        
        logger.info(f"Chatbot initialized with tables: {self.available_tables}")
    
    def update_tables(self, tables: Dict[str, pd.DataFrame]):
        """Update the available data tables."""
        self.tables = tables
        self.available_tables = list(self.tables.keys())
        logger.info(f"Updated tables: {self.available_tables}")
    
    def answer_query(self, query: str) -> str:
        """
        Main query handler that analyzes the query and provides dynamic responses.
        
        Args:
            query: User's natural language question
        
        Returns:
            Formatted answer string based on actual data
        """
        query_lower = query.lower().strip()
        
        try:
            # If we have no data, explain that first
            if not self.tables or all(df.empty if isinstance(df, pd.DataFrame) else True for df in self.tables.values()):
                return self._handle_no_data_available()
            
            # Enhanced query routing with data-driven responses
            if self._is_best_time_query(query_lower):
                response = self._handle_best_time_query_dynamic(query_lower)
            elif self._is_avoid_time_query(query_lower):
                response = self._handle_avoid_time_query_dynamic(query_lower)
            elif self._is_slot_tuning_query(query_lower):
                response = self._handle_slot_tuning_query_dynamic(query_lower)
            elif self._is_congestion_query(query_lower):
                response = self._handle_congestion_query_dynamic(query_lower)
            elif self._is_delay_prediction_query(query_lower):
                response = self._handle_delay_prediction_query_dynamic(query_lower)
            elif self._is_impact_query(query_lower):
                response = self._handle_impact_query_dynamic(query_lower)
            elif self._is_general_stats_query(query_lower):
                response = self._handle_general_stats_query_dynamic(query_lower)
            elif self._is_airline_query(query_lower):
                response = self._handle_airline_query_dynamic(query_lower)
            elif self._is_route_query(query_lower):
                response = self._handle_route_query_dynamic(query_lower)
            else:
                response = self._handle_dynamic_fallback(query_lower)
        
        except Exception as e:
            logger.error(f"Error processing query '{query}': {e}")
            return f"I encountered an error while processing your question: {str(e)}. Please try rephrasing your question or check if the required data is available."
        
        # Enhance with OpenAI if available
        if self.use_openai:
            try:
                response = self._enhance_with_openai(response, query)
            except Exception as e:
                logger.error(f"Error enhancing response with OpenAI: {e}")
                # Continue with original response if OpenAI fails
        
        return response
    
    def _is_best_time_query(self, query: str) -> bool:
        """Check if query is asking for best departure times."""
        keywords = ['best time', 'optimal time', 'recommend time', 'when to depart', 'best slot', 'good time']
        return any(keyword in query for keyword in keywords)
    
    def _is_avoid_time_query(self, query: str) -> bool:
        """Check if query is asking about times to avoid."""
        keywords = ['avoid', 'busy', 'congested', 'worst time', 'peak hour', 'high delay']
        return any(keyword in query for keyword in keywords)
    
    def _is_slot_tuning_query(self, query: str) -> bool:
        """Check if query is about moving/shifting flight times."""
        keywords = ['move', 'shift', 'reschedule', 'change time', 'tune', 'delay impact', 'should i move']
        return any(keyword in query for keyword in keywords)
    
    def _is_congestion_query(self, query: str) -> bool:
        """Check if query is about slot congestion."""
        keywords = ['congestion', 'capacity', 'utilization', 'slot load', 'busy slot', 'traffic']
        return any(keyword in query for keyword in keywords)
    
    def _is_delay_prediction_query(self, query: str) -> bool:
        """Check if query is asking about delay predictions."""
        keywords = ['delay', 'late', 'on time', 'will be delayed', 'risk', 'predict']
        return any(keyword in query for keyword in keywords)
    
    def _is_impact_query(self, query: str) -> bool:
        """Check if query is about flight impact analysis."""
        keywords = ['impact', 'disruption', 'cascade', 'affect', 'influence', 'spreader']
        return any(keyword in query for keyword in keywords)
    
    def _is_general_stats_query(self, query: str) -> bool:
        """Check if query is asking for general statistics."""
        keywords = ['statistics', 'summary', 'overview', 'data', 'total', 'count', 'average']
        return any(keyword in query for keyword in keywords)
    
    def _is_airline_query(self, query: str) -> bool:
        """Check if query is asking about specific airlines."""
        keywords = ['airline', 'carrier', 'ai ', '6e', 'indigo', 'air india', 'spicejet', 'vistara']
        return any(keyword in query for keyword in keywords)
    
    def _is_route_query(self, query: str) -> bool:
        """Check if query is asking about specific routes."""
        keywords = ['route', 'mumbai', 'delhi', 'bom', 'del', 'vabb', 'vidp', 'from', 'to']
        return any(keyword in query for keyword in keywords)
        return any(keyword in query for keyword in keywords)
    
    def _is_delay_prediction_query(self, query: str) -> bool:
        """Check if query is about delay predictions."""
        keywords = ['delay predict', 'will delay', 'on time', 'delay risk', 'probability']
        return any(keyword in query for keyword in keywords)
    
    def _is_impact_query(self, query: str) -> bool:
        """Check if query is about cascading impact."""
        keywords = ['impact', 'cascade', 'spread', 'affect other', 'ripple effect']
        return any(keyword in query for keyword in keywords)
    
    def _is_general_stats_query(self, query: str) -> bool:
        """Check if query is asking for general statistics."""
        keywords = ['statistics', 'summary', 'overview', 'how many', 'total flights']
        return any(keyword in query for keyword in keywords)
    
    def _extract_route(self, query: str) -> Optional[str]:
        """Extract route from query (e.g., BOM-DEL, Mumbai-Delhi)."""
        # Look for ICAO codes
        icao_pattern = r'\b(VABB|VIDP|BOM|DEL)\b'
        icao_matches = re.findall(icao_pattern, query.upper())
        
        if len(icao_matches) >= 2:
            return f"{icao_matches[0]}-{icao_matches[1]}"
        
        # Look for city names
        city_pattern = r'\b(mumbai|delhi|bom|del)\b'
        city_matches = re.findall(city_pattern, query.lower())
        
        if len(city_matches) >= 2:
            city_map = {'mumbai': 'BOM', 'delhi': 'DEL', 'bom': 'BOM', 'del': 'DEL'}
            return f"{city_map[city_matches[0]]}-{city_map[city_matches[1]]}"
        
        return None
    
    def _extract_time(self, query: str) -> Optional[int]:
        """Extract hour from query."""
        # Look for time patterns like "07:00", "7 AM", "19:30"
        time_patterns = [
            r'\b(\d{1,2}):(\d{2})\b',  # HH:MM format
            r'\b(\d{1,2})\s*(?:am|pm)\b',  # 12-hour format
            r'\b(\d{1,2})\s*(?:hour|h)\b'  # Hour only
        ]
        
        for pattern in time_patterns:
            matches = re.findall(pattern, query)
            if matches:
                try:
                    if isinstance(matches[0], tuple):
                        return int(matches[0][0])
                    else:
                        return int(matches[0])
                except:
                    continue
        
        return None
    
    def _extract_flight_id(self, query: str) -> Optional[str]:
        """Extract flight ID from query."""
        # Look for flight number patterns
        flight_patterns = [
            r'\b([A-Z]{2}\d{3,4})\b',  # AI123, 6E456
            r'\bflight\s+([A-Z0-9]+)\b',  # flight AI123
            r'\b([A-Z0-9]+)\s+flight\b'   # AI123 flight
        ]
        
        for pattern in flight_patterns:
            matches = re.findall(pattern, query.upper())
            if matches:
                return matches[0]
        
        return None
    
    def _handle_best_time_query(self, query: str) -> str:
        """Handle queries about best departure times."""
        route = self._extract_route(query)
        
        # Look for best windows table
        if 'best_windows' in self.tables:
            best_windows = self.tables['best_windows']
            
            if route and 'route' in best_windows.columns:
                route_data = best_windows[best_windows['route'] == route]
                if not route_data.empty:
                    best_times = route_data.head(3)
                    response = f"Best departure times for {route}:\\n"
                    for _, row in best_times.iterrows():
                        hour = row.get('hour', 'N/A')
                        avg_delay = row.get('avg_delay_min', 0)
                        response += f"• {hour:02d}:00 - Average delay: {avg_delay:.1f} minutes\\n"
                    return response
                else:
                    return f"No data found for route {route}. Available routes: {list(best_windows['route'].unique())[:5]}"
            else:
                # General best times
                if 'hour' in best_windows.columns and 'avg_delay_min' in best_windows.columns:
                    best_times = best_windows.nsmallest(3, 'avg_delay_min')
                    response = "Best departure times (lowest average delay):\\n"
                    for _, row in best_times.iterrows():
                        hour = row.get('hour', 'N/A')
                        avg_delay = row.get('avg_delay_min', 0)
                        response += f"• {hour:02d}:00 - Average delay: {avg_delay:.1f} minutes\\n"
                    return response
        
        # Fallback to processed data
        if 'processed_data' in self.tables:
            df = self.tables['processed_data']
            if 'hour' in df.columns and 'dep_delay_min' in df.columns:
                hourly_stats = df.groupby('hour')['dep_delay_min'].mean().sort_values()
                best_hours = hourly_stats.head(3)
                
                response = "Best departure times based on historical data:\\n"
                for hour, avg_delay in best_hours.items():
                    response += f"• {hour:02d}:00 - Average delay: {avg_delay:.1f} minutes\\n"
                return response
        
        return "I don't have enough data to recommend best departure times. Please upload and process flight data first."
    
    def _handle_avoid_time_query(self, query: str) -> str:
        """Handle queries about times to avoid."""
        time_hour = self._extract_time(query)
        
        # Look for avoid windows table
        if 'avoid_windows' in self.tables:
            avoid_windows = self.tables['avoid_windows']
            
            if time_hour and 'hour' in avoid_windows.columns:
                hour_data = avoid_windows[avoid_windows['hour'] == time_hour]
                if not hour_data.empty:
                    row = hour_data.iloc[0]
                    avg_delay = row.get('avg_delay_min', 0)
                    p90_delay = row.get('p90_delay_min', 0)
                    return f"Hour {time_hour:02d}:00 shows high congestion with average delay of {avg_delay:.1f} minutes and 90th percentile delay of {p90_delay:.1f} minutes."
            
            # General worst times
            if 'avg_delay_min' in avoid_windows.columns:
                worst_times = avoid_windows.nlargest(3, 'avg_delay_min')
                response = "Times to avoid (highest average delays):\\n"
                for _, row in worst_times.iterrows():
                    hour = row.get('hour', 'N/A')
                    avg_delay = row.get('avg_delay_min', 0)
                    response += f"• {hour:02d}:00 - Average delay: {avg_delay:.1f} minutes\\n"
                return response
        
        # Fallback to processed data
        if 'processed_data' in self.tables:
            df = self.tables['processed_data']
            if 'hour' in df.columns and 'dep_delay_min' in df.columns:
                hourly_stats = df.groupby('hour')['dep_delay_min'].mean().sort_values(ascending=False)
                worst_hours = hourly_stats.head(3)
                
                response = "Times to avoid based on historical data:\\n"
                for hour, avg_delay in worst_hours.items():
                    response += f"• {hour:02d}:00 - Average delay: {avg_delay:.1f} minutes\\n"
                return response
        
        return "I don't have enough data about congested time slots. Please process flight data first."
    
    def _handle_slot_tuning_query(self, query: str) -> str:
        """Handle queries about flight rescheduling."""
        flight_id = self._extract_flight_id(query)
        
        if not flight_id:
            return "Please specify a flight number (e.g., AI123, 6E456) to analyze rescheduling options."
        
        # Look for tuner results
        if 'tuner_results' in self.tables:
            tuner_results = self.tables['tuner_results']
            
            if 'flight_id' in tuner_results.columns:
                flight_result = tuner_results[tuner_results['flight_id'] == flight_id]
                if not flight_result.empty:
                    result = flight_result.iloc[0]
                    
                    if result.get('success', False):
                        shift = result.get('best_shift_min', 0)
                        improvement = result.get('improvement', 0)
                        new_delay = result.get('predicted_delay', 0)
                        
                        response = f"Flight {flight_id} rescheduling analysis:\\n"
                        response += f"• Recommended shift: {shift:+d} minutes\\n"
                        response += f"• Predicted new delay: {new_delay:.1f} minutes\\n"
                        response += f"• Expected improvement: {improvement:.1f} minutes\\n"
                        
                        return response
                    else:
                        error = result.get('error', 'Unknown error')
                        return f"Could not reschedule flight {flight_id}: {error}"
        
        return f"No rescheduling analysis found for flight {flight_id}. Please run the slot tuner first."
    
    def _handle_congestion_query(self, query: str) -> str:
        """Handle queries about slot congestion."""
        if 'slot_analysis' in self.tables:
            slot_analysis = self.tables['slot_analysis']
            
            # Find most congested slots
            if 'total_utilization' in slot_analysis.columns:
                congested_slots = slot_analysis.nlargest(5, 'total_utilization')
                
                response = "Most congested time slots:\\n"
                for _, row in congested_slots.iterrows():
                    slot_time = row.get('slot_key', 'Unknown')
                    utilization = row.get('total_utilization', 0) * 100
                    dep_load = row.get('dep_slot_load', 0)
                    
                    response += f"• {slot_time}: {utilization:.1f}% utilized ({dep_load} departures)\\n"
                
                return response
        
        # Fallback to processed data
        if 'processed_data' in self.tables:
            df = self.tables['processed_data']
            if 'dep_slot_load' in df.columns and 'slot_key' in df.columns:
                slot_loads = df.groupby('slot_key')['dep_slot_load'].first().sort_values(ascending=False)
                top_congested = slot_loads.head(5)
                
                response = "Most congested time slots (by departure count):\\n"
                for slot_key, load in top_congested.items():
                    response += f"• {slot_key}: {load} departures\\n"
                
                return response
        
        return "No congestion data available. Please process flight data first."
    
    def _handle_delay_prediction_query(self, query: str) -> str:
        """Handle queries about delay predictions."""
        flight_id = self._extract_flight_id(query)
        
        if 'risk_scores' in self.tables:
            risk_scores = self.tables['risk_scores']
            
            if flight_id and 'flight_id' in risk_scores.columns:
                flight_risk = risk_scores[risk_scores['flight_id'] == flight_id]
                if not flight_risk.empty:
                    risk = flight_risk.iloc[0]
                    delay_prob = risk.get('delay_probability', 0) * 100
                    predicted_delay = risk.get('predicted_delay_minutes', 0)
                    
                    response = f"Delay prediction for flight {flight_id}:\\n"
                    response += f"• Delay probability (>15min): {delay_prob:.1f}%\\n"
                    response += f"• Predicted delay: {predicted_delay:.1f} minutes\\n"
                    
                    if delay_prob > 70:
                        response += "• Risk level: HIGH - Consider rescheduling\\n"
                    elif delay_prob > 40:
                        response += "• Risk level: MEDIUM - Monitor closely\\n"
                    else:
                        response += "• Risk level: LOW - Likely on time\\n"
                    
                    return response
            
            # General delay statistics
            if 'delay_probability' in risk_scores.columns:
                avg_delay_prob = risk_scores['delay_probability'].mean() * 100
                high_risk_flights = (risk_scores['delay_probability'] > 0.7).sum()
                total_flights = len(risk_scores)
                
                response = f"Overall delay statistics:\\n"
                response += f"• Average delay probability: {avg_delay_prob:.1f}%\\n"
                response += f"• High-risk flights (>70% delay prob): {high_risk_flights}/{total_flights}\\n"
                
                return response
        
        return "No delay prediction data available. Please run the risk scoring analysis first."
    
    def _handle_impact_query(self, query: str) -> str:
        """Handle queries about cascading impact."""
        if 'top_spreaders' in self.tables:
            top_spreaders = self.tables['top_spreaders']
            
            if not top_spreaders.empty:
                response = "Flights with highest cascading impact:\\n"
                
                for i, (_, row) in enumerate(top_spreaders.head(5).iterrows()):
                    flight_id = row.get('flight_id', 'Unknown')
                    route = row.get('route', 'Unknown')
                    impact_score = row.get('weighted_impact_score', 0)
                    predicted_delay = row.get('predicted_delay', 0)
                    
                    response += f"{i+1}. {flight_id} ({route}): Impact {impact_score:.1f}, Delay {predicted_delay:.1f}min\\n"
                
                return response
        
        return "No cascading impact analysis available. Please run the impact analysis first."
    
    def _handle_general_stats_query(self, query: str) -> str:
        """Handle general statistics queries."""
        # Look for processed data in multiple possible locations
        data_sources = ['processed_data', 'live_processed_data', 'analytics_summary']
        df = None
        
        for source in data_sources:
            if source in self.tables and isinstance(self.tables[source], pd.DataFrame) and not self.tables[source].empty:
                df = self.tables[source]
                break
        
        if df is not None:
            total_flights = len(df)
            unique_routes = df['route'].nunique() if 'route' in df.columns else 0
            unique_airlines = df['airline'].nunique() if 'airline' in df.columns else 0
            
            response = f"📊 **Flight Data Summary:**\\n\\n"
            response += f"• **Total flights**: {total_flights:,}\\n"
            response += f"• **Unique routes**: {unique_routes}\\n"
            response += f"• **Airlines**: {unique_airlines}\\n"
            
            if 'dep_delay_min' in df.columns:
                avg_delay = df['dep_delay_min'].mean()
                median_delay = df['dep_delay_min'].median()
                delayed_flights = (df['dep_delay_min'] >= 15).sum()
                on_time_rate = (1 - delayed_flights / total_flights) * 100
                
                response += f"• **Average delay**: {avg_delay:.1f} minutes\\n"
                response += f"• **Median delay**: {median_delay:.1f} minutes\\n"
                response += f"• **On-time performance**: {on_time_rate:.1f}%\\n"
                response += f"• **Flights delayed ≥15min**: {delayed_flights:,} ({100-on_time_rate:.1f}%)\\n"
            
            return response
        
        return "⚠️ No flight data available. Please process flight data first using the Live OpenSky Analysis page."
    
    def _handle_unknown_query(self, query: str) -> str:
        """Handle queries that don't match known patterns."""
        capabilities = [
            "• Best departure times: 'What's the best time to fly BOM-DEL?'",
            "• Times to avoid: 'Which hours are most congested?'",
            "• Flight rescheduling: 'Should I move flight AI123 by 30 minutes?'",
            "• Delay predictions: 'Will flight 6E456 be delayed?'",
            "• Impact analysis: 'Which flights cause the most disruption?'",
            "• General statistics: 'Show me flight data summary'"
        ]
        
        response = "I can help you with flight scheduling questions. Here's what I can do:\\n\\n"
        response += "\\n".join(capabilities)
        response += "\\n\\nTry asking something like: 'What's the best time to depart from Mumbai to Delhi?'"
        
        return response
    
    def _enhance_with_openai(self, base_response: str, query: str) -> str:
        """Enhance response using OpenAI if available."""
        if not self.use_openai or not self.openai_client:
            return base_response
        
        try:
            # Prepare context about available data
            data_context = []
            for table_name, df in self.tables.items():
                if df is not None and not df.empty:
                    data_context.append(f"{table_name}: {len(df)} records")
            
            context_str = ", ".join(data_context) if data_context else "No data available"
            
            prompt = f"""
            You are a flight scheduling assistant. A user asked: "{query}"
            
            Based on the flight data analysis, here's the initial response:
            {base_response}
            
            Available data: {context_str}
            
            Please enhance this response by:
            1. Making it more conversational and helpful
            2. Adding relevant insights or recommendations
            3. Suggesting follow-up questions or actions
            4. Keeping it concise but informative
            
            Use emoji and formatting to make it engaging. Focus on actionable insights for flight scheduling.
            """
            
            response = self.openai_client.chat.completions.create(
                model=self.openai_config['model'],
                messages=[
                    {"role": "system", "content": "You are a helpful flight scheduling assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.openai_config['temperature'],
                max_tokens=300
            )
            
            enhanced_response = response.choices[0].message.content.strip()
            logger.info("Enhanced response with OpenAI")
            return enhanced_response
            
        except Exception as e:
            logger.error(f"Error enhancing response with OpenAI: {e}")
            return base_response

    def _handle_no_data_available(self) -> str:
        """Handle queries when no data is available."""
        return """
📊 **No Flight Data Available**

I don't have any flight data to analyze yet. To get started:

1. **Upload Data**: Use the "Upload and Process" page to load flight data
2. **Fetch Live Data**: Connect to OpenSky API for real-time information  
3. **Use Sample Data**: Generate sample data for testing

Once data is loaded, I can help you with:
• Flight delay analysis and predictions
• Optimal departure time recommendations
• Congestion pattern insights
• Schedule optimization suggestions
"""

    def _handle_best_time_query_dynamic(self, query: str) -> str:
        """Provide dynamic best time recommendations based on actual data."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to recommend optimal departure times. Please process your data first."
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No flight data available for analysis."
        
        # Analyze actual delay patterns by hour
        if 'hour' in df.columns and 'dep_delay_min' in df.columns:
            hourly_delays = df.groupby('hour')['dep_delay_min'].agg(['mean', 'count']).reset_index()
            hourly_delays = hourly_delays[hourly_delays['count'] >= 5]  # Only hours with sufficient data
            
            if not hourly_delays.empty:
                best_hours = hourly_delays.nsmallest(3, 'mean')
                worst_hours = hourly_delays.nlargest(3, 'mean')
                
                response = "🕒 **Best Departure Times (Based on Your Data)**\n\n"
                response += "**Recommended Hours (Lowest Average Delays):**\n"
                for _, row in best_hours.iterrows():
                    hour = int(row['hour'])
                    avg_delay = row['mean']
                    flights = int(row['count'])
                    response += f"• **{hour:02d}:00-{(hour+1)%24:02d}:00**: {avg_delay:.1f} min avg delay ({flights} flights)\n"
                
                response += "\n**Hours to Avoid (Highest Average Delays):**\n"
                for _, row in worst_hours.iterrows():
                    hour = int(row['hour'])
                    avg_delay = row['mean']
                    flights = int(row['count'])
                    response += f"• **{hour:02d}:00-{(hour+1)%24:02d}:00**: {avg_delay:.1f} min avg delay ({flights} flights)\n"
                
                # Add route-specific recommendations if route mentioned
                if any(route in query for route in ['mumbai', 'delhi', 'bom', 'del']):
                    if 'route' in df.columns:
                        route_delays = df.groupby(['route', 'hour'])['dep_delay_min'].mean().reset_index()
                        if not route_delays.empty:
                            response += "\n**Route-Specific Insights Available** - Ask about specific routes for detailed recommendations."
                
                return response
        
        return "📊 I need hourly delay data to provide time recommendations. Please ensure your data includes departure times and delays."

    def _handle_avoid_time_query_dynamic(self, query: str) -> str:
        """Provide dynamic congestion avoidance recommendations."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to identify congested time periods. Please process your flight data first using the Upload & Process page."
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No flight data available for congestion analysis. Please load some flight data first."
        
        # Check if required columns exist
        if 'hour' not in df.columns:
            return "📊 Missing hourly data. Please ensure your flight data includes departure times."
        
        # Analyze congestion patterns
        response = "⚠️ **Time Periods to Avoid (Based on Your Data)**\n\n"
        
        try:
            # Flight volume by hour with error handling
            hourly_volume = df['hour'].value_counts().sort_index()
            if len(hourly_volume) == 0:
                return "📊 No hourly flight data available for analysis."
            
            busy_hours = hourly_volume.nlargest(min(5, len(hourly_volume)))
            
            response += "**Busiest Hours (High Traffic Volume):**\n"
            for hour, count in busy_hours.items():
                response += f"• **{hour:02d}:00-{(hour+1)%24:02d}:00**: {count} flights\n"
        except Exception as e:
            logger.error(f"Error analyzing hourly volume: {e}")
            response += "❌ Error analyzing flight volume patterns.\n"
        
        # High delay hours analysis
        if 'dep_delay_min' in df.columns:
            try:
                delay_data = df[df['dep_delay_min'].notna()]
                if len(delay_data) > 0:
                    delay_by_hour = delay_data.groupby('hour')['dep_delay_min'].agg(['mean', 'count']).reset_index()
                    delay_by_hour = delay_by_hour[delay_by_hour['count'] >= 3]  # Reduced threshold
                    
                    if len(delay_by_hour) > 0:
                        high_delay_hours = delay_by_hour.nlargest(min(3, len(delay_by_hour)), 'mean')
                        
                        response += "\n**High Delay Risk Hours:**\n"
                        for _, row in high_delay_hours.iterrows():
                            hour = int(row['hour'])
                            avg_delay = row['mean']
                            response += f"• **{hour:02d}:00-{(hour+1)%24:02d}:00**: {avg_delay:.1f} min average delay\n"
                    else:
                        response += "\n**Delay Analysis**: Insufficient data for reliable delay patterns.\n"
                else:
                    response += "\n**Delay Analysis**: No delay data available.\n"
            except Exception as e:
                logger.error(f"Error analyzing delays by hour: {e}")
                response += "\n❌ Error analyzing delay patterns.\n"
        
        # Add slot load analysis if available
        if 'dep_slot_load' in df.columns:
            try:
                slot_data = df[df['dep_slot_load'].notna()]
                if len(slot_data) > 0:
                    high_load_threshold = slot_data['dep_slot_load'].quantile(0.8)
                    high_load_data = slot_data[slot_data['dep_slot_load'] >= high_load_threshold]
                    
                    if not high_load_data.empty:
                        congested_hours = high_load_data['hour'].value_counts().head(3)
                        if len(congested_hours) > 0:
                            response += "\n**Most Congested Departure Slots:**\n"
                            for hour, count in congested_hours.items():
                                response += f"• **{hour:02d}:00-{(hour+1)%24:02d}:00**: {count} high-load periods\n"
            except Exception as e:
                logger.error(f"Error analyzing slot congestion: {e}")
                response += "\n❌ Error analyzing slot congestion patterns.\n"
        
        if len(response.strip()) <= len("⚠️ **Time Periods to Avoid (Based on Your Data)**"):
            return "📊 Unable to analyze congestion patterns with the available data. Please ensure your flight data includes departure times and delay information."
        
        return response

    def _handle_congestion_query_dynamic(self, query: str) -> str:
        """Analyze slot congestion based on actual data."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to analyze slot congestion."
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No flight data available for congestion analysis."
        
        response = "🚦 **Slot Congestion Analysis**\n\n"
        
        if 'dep_slot_load' in df.columns and 'arr_slot_load' in df.columns:
            avg_dep_load = df['dep_slot_load'].mean()
            avg_arr_load = df['arr_slot_load'].mean()
            max_dep_load = df['dep_slot_load'].max()
            max_arr_load = df['arr_slot_load'].max()
            
            response += f"**Average Slot Utilization:**\n"
            response += f"• Departure slots: {avg_dep_load:.1f} flights per slot\n"
            response += f"• Arrival slots: {avg_arr_load:.1f} flights per slot\n"
            response += f"• Peak departure load: {max_dep_load} flights\n"
            response += f"• Peak arrival load: {max_arr_load} flights\n"
            
            # Congestion distribution
            if 'is_congested_dep' in df.columns:
                congested_pct = (df['is_congested_dep'] == 1).mean() * 100
                response += f"• Congested departure slots: {congested_pct:.1f}% of time\n"
        
        # Hour-by-hour breakdown
        if 'hour' in df.columns and 'dep_slot_load' in df.columns:
            hourly_load = df.groupby('hour')['dep_slot_load'].mean().sort_values(ascending=False)
            response += "\n**Peak Congestion Hours:**\n"
            for hour, load in hourly_load.head(5).items():
                response += f"• {hour:02d}:00-{(hour+1)%24:02d}:00: {load:.1f} avg flights per slot\n"
        
        return response

    def _handle_delay_prediction_query_dynamic(self, query: str) -> str:
        """Provide delay insights based on actual data."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to analyze delay patterns."
        
        df = self.tables['processed_data']
        if df.empty or 'dep_delay_min' not in df.columns:
            return "📊 No delay data available for analysis."
        
        response = "⏰ **Delay Analysis (Based on Your Data)**\n\n"
        
        # Overall delay statistics
        valid_delays = df['dep_delay_min'].dropna()
        if len(valid_delays) > 0:
            avg_delay = valid_delays.mean()
            median_delay = valid_delays.median()
            on_time_rate = (valid_delays <= 15).mean() * 100
            
            response += f"**Overall Performance:**\n"
            response += f"• Average delay: {avg_delay:.1f} minutes\n"
            response += f"• Median delay: {median_delay:.1f} minutes\n"
            response += f"• On-time performance: {on_time_rate:.1f}% (≤15 min delay)\n"
            
            # Delay risk by hour
            if 'hour' in df.columns:
                hourly_risk = df.groupby('hour')['dep_delay_min'].agg(['mean', 'count']).reset_index()
                hourly_risk = hourly_risk[hourly_risk['count'] >= 3]
                high_risk_hours = hourly_risk.nlargest(3, 'mean')
                
                response += "\n**Highest Delay Risk Hours:**\n"
                for _, row in high_risk_hours.iterrows():
                    hour = int(row['hour'])
                    risk = row['mean']
                    response += f"• {hour:02d}:00-{(hour+1)%24:02d}:00: {risk:.1f} min average delay\n"
            
            # Airline performance if available
            if 'airline' in df.columns:
                airline_delays = df.groupby('airline')['dep_delay_min'].agg(['mean', 'count']).reset_index()
                airline_delays = airline_delays[airline_delays['count'] >= 5]
                if not airline_delays.empty:
                    best_airline = airline_delays.loc[airline_delays['mean'].idxmin()]
                    worst_airline = airline_delays.loc[airline_delays['mean'].idxmax()]
                    
                    response += f"\n**Airline Performance:**\n"
                    response += f"• Best: {best_airline['airline']} ({best_airline['mean']:.1f} min avg)\n"
                    response += f"• Needs improvement: {worst_airline['airline']} ({worst_airline['mean']:.1f} min avg)\n"
        
        return response

    def _handle_airline_query_dynamic(self, query: str) -> str:
        """Analyze airline-specific performance."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to analyze airline performance."
        
        df = self.tables['processed_data']
        if df.empty or 'airline' not in df.columns:
            return "📊 No airline data available for analysis."
        
        response = "✈️ **Airline Performance Analysis**\n\n"
        
        # Overall airline statistics
        airline_stats = df.groupby('airline').agg({
            'flight_id': 'count',
            'dep_delay_min': ['mean', 'median'] if 'dep_delay_min' in df.columns else 'count'
        }).round(1)
        
        airline_stats.columns = ['flights', 'avg_delay', 'med_delay'] if 'dep_delay_min' in df.columns else ['flights']
        airline_stats = airline_stats.reset_index().sort_values('flights', ascending=False)
        
        response += "**Flight Volume & Delay Performance:**\n"
        for _, row in airline_stats.head(5).iterrows():
            airline = row['airline']
            flights = int(row['flights'])
            if 'avg_delay' in airline_stats.columns:
                avg_delay = row['avg_delay']
                response += f"• **{airline}**: {flights} flights, {avg_delay:.1f} min avg delay\n"
            else:
                response += f"• **{airline}**: {flights} flights\n"
        
        # Check if specific airline mentioned in query
        mentioned_airlines = []
        for airline in df['airline'].unique():
            if str(airline).lower() in query:
                mentioned_airlines.append(airline)
        
        if mentioned_airlines:
            response += f"\n**Specific Airline Analysis:**\n"
            for airline in mentioned_airlines:
                airline_data = df[df['airline'] == airline]
                if not airline_data.empty:
                    flights = len(airline_data)
                    if 'dep_delay_min' in airline_data.columns:
                        avg_delay = airline_data['dep_delay_min'].mean()
                        on_time = (airline_data['dep_delay_min'] <= 15).mean() * 100
                        response += f"• **{airline}**: {flights} flights, {avg_delay:.1f} min avg delay, {on_time:.1f}% on-time\n"
        
        return response

    def _handle_route_query_dynamic(self, query: str) -> str:
        """Analyze route-specific performance."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to analyze route performance."
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No route data available for analysis."
        
        response = "🛣️ **Route Performance Analysis**\n\n"
        
        if 'route' in df.columns:
            route_stats = df.groupby('route').agg({
                'flight_id': 'count',
                'dep_delay_min': ['mean', 'median'] if 'dep_delay_min' in df.columns else 'count'
            }).round(1)
            
            route_stats.columns = ['flights', 'avg_delay', 'med_delay'] if 'dep_delay_min' in df.columns else ['flights']
            route_stats = route_stats.reset_index().sort_values('flights', ascending=False)
            
            response += "**Top Routes by Volume:**\n"
            for _, row in route_stats.head(5).iterrows():
                route = row['route']
                flights = int(row['flights'])
                if 'avg_delay' in route_stats.columns:
                    avg_delay = row['avg_delay']
                    response += f"• **{route}**: {flights} flights, {avg_delay:.1f} min avg delay\n"
                else:
                    response += f"• **{route}**: {flights} flights\n"
        
        # Directional analysis if we have from/to data
        if 'From' in df.columns and 'To' in df.columns:
            # Mumbai-Delhi analysis
            mumbai_delhi = df[(df['From'].str.contains('VABB|BOM', na=False)) & 
                             (df['To'].str.contains('VIDP|DEL', na=False))]
            delhi_mumbai = df[(df['From'].str.contains('VIDP|DEL', na=False)) & 
                             (df['To'].str.contains('VABB|BOM', na=False))]
            
            if not mumbai_delhi.empty or not delhi_mumbai.empty:
                response += "\n**Mumbai-Delhi Corridor:**\n"
                if not mumbai_delhi.empty:
                    bom_del_flights = len(mumbai_delhi)
                    if 'dep_delay_min' in mumbai_delhi.columns:
                        bom_del_delay = mumbai_delhi['dep_delay_min'].mean()
                        response += f"• **Mumbai → Delhi**: {bom_del_flights} flights, {bom_del_delay:.1f} min avg delay\n"
                    else:
                        response += f"• **Mumbai → Delhi**: {bom_del_flights} flights\n"
                
                if not delhi_mumbai.empty:
                    del_bom_flights = len(delhi_mumbai)
                    if 'dep_delay_min' in delhi_mumbai.columns:
                        del_bom_delay = delhi_mumbai['dep_delay_min'].mean()
                        response += f"• **Delhi → Mumbai**: {del_bom_flights} flights, {del_bom_delay:.1f} min avg delay\n"
                    else:
                        response += f"• **Delhi → Mumbai**: {del_bom_flights} flights\n"
        
        return response

    def _handle_dynamic_fallback(self, query: str) -> str:
        """Handle queries that don't match specific patterns but try to provide useful info."""
        if 'processed_data' not in self.tables:
            return self._handle_no_data_available()
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No flight data available for analysis."
        
        # Try to extract numbers or flight codes from query
        import re
        flight_codes = re.findall(r'\b[A-Z]{2}\d{2,4}\b', query.upper())
        if flight_codes and 'flight_id' in df.columns:
            response = f"🔍 **Search Results for Flight Codes: {', '.join(flight_codes)}**\n\n"
            found_any = False
            for code in flight_codes:
                matching_flights = df[df['flight_id'].str.contains(code, case=False, na=False)]
                if not matching_flights.empty:
                    found_any = True
                    response += f"**{code}**: Found {len(matching_flights)} matching flights\n"
                    if 'dep_delay_min' in matching_flights.columns:
                        avg_delay = matching_flights['dep_delay_min'].mean()
                        response += f"  • Average delay: {avg_delay:.1f} minutes\n"
            
            if not found_any:
                response += "No matching flights found in the current dataset."
            return response
        
        # Generic data summary for unclear queries
        return self._handle_general_stats_query_dynamic(query)

    def _handle_general_stats_query_dynamic(self, query: str) -> str:
        """Provide comprehensive dynamic statistics based on actual data."""
        if 'processed_data' not in self.tables:
            return "📊 I need processed flight data to provide statistics. Please process your data first."
        
        df = self.tables['processed_data']
        if df.empty:
            return "📊 No flight data available for statistical analysis."
        
        response = "📊 **Comprehensive Flight Data Analysis**\n\n"
        
        # Basic statistics
        total_flights = len(df)
        response += f"**Dataset Overview:**\n"
        response += f"• Total flights analyzed: {total_flights:,}\n"
        
        if 'airline' in df.columns:
            unique_airlines = df['airline'].nunique()
            top_airline = df['airline'].value_counts().index[0]
            top_airline_count = df['airline'].value_counts().iloc[0]
            response += f"• Airlines: {unique_airlines} ({top_airline} leads with {top_airline_count} flights)\n"
        
        if 'route' in df.columns:
            unique_routes = df['route'].nunique()
            top_route = df['route'].value_counts().index[0]
            top_route_count = df['route'].value_counts().iloc[0]
            response += f"• Routes: {unique_routes} ({top_route} most frequent with {top_route_count} flights)\n"
        
        # Delay analysis
        if 'dep_delay_min' in df.columns:
            valid_delays = df['dep_delay_min'].dropna()
            if len(valid_delays) > 0:
                avg_delay = valid_delays.mean()
                median_delay = valid_delays.median()
                std_delay = valid_delays.std()
                min_delay = valid_delays.min()
                max_delay = valid_delays.max()
                
                on_time_flights = (valid_delays <= 15).sum()
                delayed_flights = (valid_delays > 15).sum()
                severely_delayed = (valid_delays > 60).sum()
                
                response += f"\n**Delay Performance:**\n"
                response += f"• Average delay: {avg_delay:.1f} ± {std_delay:.1f} minutes\n"
                response += f"• Median delay: {median_delay:.1f} minutes\n"
                response += f"• Range: {min_delay:.0f} to {max_delay:.0f} minutes\n"
                response += f"• On-time (≤15 min): {on_time_flights} flights ({on_time_flights/len(valid_delays)*100:.1f}%)\n"
                response += f"• Delayed (>15 min): {delayed_flights} flights ({delayed_flights/len(valid_delays)*100:.1f}%)\n"
                response += f"• Severely delayed (>60 min): {severely_delayed} flights ({severely_delayed/len(valid_delays)*100:.1f}%)\n"
        
        # Time distribution
        if 'hour' in df.columns:
            peak_hour = df['hour'].value_counts().index[0]
            peak_count = df['hour'].value_counts().iloc[0]
            quiet_hour = df['hour'].value_counts().index[-1]
            quiet_count = df['hour'].value_counts().iloc[-1]
            
            response += f"\n**Traffic Patterns:**\n"
            response += f"• Peak hour: {peak_hour:02d}:00 ({peak_count} flights)\n"
            response += f"• Quietest hour: {quiet_hour:02d}:00 ({quiet_count} flights)\n"
        
        # Congestion analysis
        if 'dep_slot_load' in df.columns:
            avg_slot_load = df['dep_slot_load'].mean()
            max_slot_load = df['dep_slot_load'].max()
            if 'is_congested_dep' in df.columns:
                congestion_rate = (df['is_congested_dep'] == 1).mean() * 100
                response += f"\n**Congestion Metrics:**\n"
                response += f"• Average slot load: {avg_slot_load:.1f} flights\n"
                response += f"• Peak slot load: {max_slot_load} flights\n"
                response += f"• Congested periods: {congestion_rate:.1f}% of time\n"
        
        # Data quality
        response += f"\n**Data Quality:**\n"
        key_columns = ['flight_id', 'airline', 'route', 'dep_delay_min', 'hour']
        for col in key_columns:
            if col in df.columns:
                missing_pct = df[col].isna().mean() * 100
                response += f"• {col}: {100-missing_pct:.1f}% complete\n"
        
        return response
