# Copilot Instructions

<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

This is a Flight Scheduling Decision Assist MVP for Mumbai (VABB) and Delhi (VIDP) airports.

## Project Context
- Analyzes flight data from Excel and OpenSky API
- Provides scheduling optimization insights
- Focuses on departure delay prediction and slot optimization
- Uses scikit-learn for ML models and Streamlit for UI
- Implements NLP chatbot for querying processed information

## Key Components
- ETL pipeline for Excel and OpenSky data processing
- Feature engineering for delay prediction
- ML models for classification and regression
- Slot tuner for what-if analysis
- Impact analysis for cascading delay effects
- RAG-based chatbot for natural language queries

## Data Schema
Core fields after ETL:
- flight_id, airline, From, To, route, Aircraft
- STD_dt, ATD_dt, dep_delay_min
- hour, dow, slot_key, dep_slot_load, arr_slot_load
- airline_freq, route_freq

## Coding Guidelines
- Use pandas for data processing
- Implement scikit-learn pipelines with ColumnTransformer
- Handle missing data gracefully
- Follow the structured plan for epic implementation
- Ensure capacity constraints in slot tuning
- Ground chatbot responses in processed data tables
