import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, date
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

st.set_page_config(page_title="Warehouse Environment Monitoring Report", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');
body {
    font-family: 'Roboto', sans-serif;
    background-color: #F5F7FA;
    color: #212121;
}
.stTabs [data-baseweb="tab-list"] {
    background-color: #FFFFFF;
    padding: 10px;
    border-bottom: 3px solid #1E88E5;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    overflow-x: auto;
    white-space: nowrap;
    position: sticky;
    top: 0;
    z-index: 100;
}
.stTabs [data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 700;
    padding: 12px 24px;
    margin: 0 5px;
    border-radius: 8px 8px 0 0;
    background-color: #E0E0E0;
    color: #212121;
    transition: all 0.3s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #BBDEFB;
    transform: scale(1.05);
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #1E88E5;
    color: #FFFFFF;
}
.summary-card {
    background: linear-gradient(135deg, #FFFFFF, #E3F2FD);
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    transition: transform 0.3s ease;
}
.summary-card:hover {
    transform: translateY(-5px);
}
.stButton>button {
    background-color: #1E88E5;
    color: #FFFFFF;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 700;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background-color: #1565C0;
    box-shadow: 0 0 10px rgba(30, 136, 229, 0.5);
}
.st-expander {
    border: 1px solid #E0E0E0;
    border-radius: 8px;
    margin-bottom: 15px;
}
.alert-badge {
    padding: 5px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 700;
}
.alert-high { background-color: #E53935; color: #FFFFFF; }
.alert-medium { background-color: #FF7043; color: #FFFFFF; }
.alert-low { background-color: #43A047; color: #FFFFFF; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_clean_data(uploaded_file):
    try:
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
            data = data.dropna()
            data['Timestamp'] = pd.to_datetime(data['Timestamp'])
            data['IR_Temperature_C'] = data['IR_Temperature_C'].astype(float)
            data['Air_Quality_Index'] = data['Air_Quality_Index'].astype(int)
            data['Motion_Detected'] = data['Motion_Detected'].map({'Yes': 1, 'No': 0})
            return data
        else:
            st.error("Please upload a CSV file to proceed.")
            return None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

@st.cache_data
def train_xgboost_model(data):
    try:
        features = ['IR_Temperature_C', 'Air_Quality_Index', 'Motion_Detected']
        target = 'Spoilage_Risk'
        
        le = LabelEncoder()
        y = le.fit_transform(data[target])
        X = data[features]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            eval_metric='mlogloss'
        )
        
        model.fit(X_train, y_train)
        return model, le
    except Exception as e:
        st.error(f"Error training XGBoost model: {str(e)}")
        return None, None

def automate_sensor_adjustments(data, model, le):
    try:
        features = ['IR_Temperature_C', 'Air_Quality_Index', 'Motion_Detected']
        predictions = model.predict(data[features])
        data['Predicted_Spoilage_Risk'] = le.inverse_transform(predictions)
        
        # Automation rules
        data = data.copy()  # Avoid modifying cached data
        for idx, row in data.iterrows():
            if row['Predicted_Spoilage_Risk'] == 'High':
                # Reduce temperature by 10% if high risk
                data.at[idx, 'IR_Temperature_C'] = row['IR_Temperature_C'] * 0.9
                # Improve air quality by reducing AQI by 20%
                data.at[idx, 'Air_Quality_Index'] = max(10, row['Air_Quality_Index'] * 0.8)
                # Disable motion if detected
                if row['Motion_Detected'] == 1:
                    data.at[idx, 'Motion_Detected'] = 0
            elif row['Predicted_Spoilage_Risk'] == 'Medium':
                # Reduce temperature by 5% if medium risk
                data.at[idx, 'IR_Temperature_C'] = row['IR_Temperature_C'] * 0.95
                # Improve air quality by reducing AQI by 10%
                data.at[idx, 'Air_Quality_Index'] = max(10, row['Air_Quality_Index'] * 0.9)
        
        return data
    except Exception as e:
        st.error(f"Error in sensor automation: {str(e)}")
        return data

@st.cache_data
def process_data(data, start_date, end_date, _model, _le, automate=False):
    try:
        data = data[(data['Timestamp'].dt.date >= start_date) & (data['Timestamp'].dt.date <= end_date)]
        
        if data.empty:
            return None
        
        if automate:
            data = automate_sensor_adjustments(data, _model, _le)
        
        # Making predictions for display
        features = ['IR_Temperature_C', 'Air_Quality_Index', 'Motion_Detected']
        predictions = _model.predict(data[features])
        data['Predicted_Spoilage_Risk'] = _le.inverse_transform(predictions)
        
        daily_data = data.groupby([data['Timestamp'].dt.date, 'Hall_Name', 'Product_Type']).agg({
            'IR_Temperature_C': 'mean',
            'Air_Quality_Index': 'mean',
            'Motion_Detected': 'sum',
            'Predicted_Spoilage_Risk': lambda x: x.value_counts().to_dict()
        }).reset_index()
        
        daily_data.rename(columns={
            'Timestamp': 'date',
            'Hall_Name': 'hall',
            'Product_Type': 'product',
            'IR_Temperature_C': 'avg_temp',
            'Air_Quality_Index': 'avg_aqi',
            'Motion_Detected': 'motion_count',
            'Predicted_Spoilage_Risk': 'Spoilage_Risk'
        }, inplace=True)
        
        daily_data['temp_violations'] = 0
        daily_data['aqi_violations'] = (daily_data['avg_aqi'] > 50).astype(int)
        daily_data['motion_violations'] = daily_data['motion_count']
        
        daily_data.loc[(daily_data['product'] == 'Vegetables') & (daily_data['avg_temp'] > 20), 'temp_violations'] = 1
        daily_data.loc[(daily_data['product'] == 'Meat') & (daily_data['avg_temp'] > 4), 'temp_violations'] = 1
        daily_data.loc[(~daily_data['product'].isin(['Vegetables', 'Meat'])) & (daily_data['avg_temp'] > 15), 'temp_violations'] = 1
        
        spoilage_counts = daily_data['Spoilage_Risk'].apply(pd.Series).fillna(0)
        daily_data[['Low', 'Medium', 'High']] = spoilage_counts[['Low', 'Medium', 'High']]
        
        return daily_data
    except Exception as e:
        st.error(f"Error processing data: {str(e)}")
        return None

def main():
    st.title("📊 Warehouse Environment Monitoring Report")
    
    with st.sidebar:
        st.header("🔍 Filter Options")
        uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"], help="Upload the warehouse environment dataset (e.g., warehouse_environment_data_large.csv)")
        show_sidebar = st.checkbox("Show Filters", value=True)
        automate_sensors = st.checkbox("Enable Sensor Automation", value=False, help="Automatically adjust sensor values based on spoilage risk")
        if show_sidebar:
            default_start = datetime(2025, 4, 1).date()
            default_end = datetime(2025, 4, 30).date()
            start_date, end_date = st.date_input(
                "Select Date Range",
                [default_start, default_end],
                min_value=datetime(2025, 1, 1).date(),
                max_value=datetime(2025, 12, 31).date()
            )
            if start_date > end_date:
                st.error("Start date cannot be after end date.")
                return
            st.markdown("---")
            st.caption("Use the tabs above to view hall-specific data.")
    
    with st.spinner("Loading data and training model..."):
        data = load_and_clean_data(uploaded_file)
        if data is None:
            return
        model, le = train_xgboost_model(data)
        if model is None or le is None:
            return
        processed_data = process_data(data, start_date, end_date, model, le, automate=automate_sensors)
        if processed_data is None:
            st.warning("⚠️ No data available for the selected date range.")
            return
    
    if automate_sensors:
        st.info("Sensor automation enabled: Temperature and AQI adjusted based on spoilage risk predictions.")
    
    halls = sorted(processed_data['hall'].unique())
    if not halls:
        st.warning("⚠️ No halls found in the selected date range.")
        return
    
    tabs = st.tabs([f"🏠 {hall}" for hall in halls])
    
    with st.expander("📝 General Summary", expanded=True):
        st.write("""
        This report uses XGBoost to predict spoilage risks based on environmental conditions across warehouse halls. Key metrics include IR temperature, air quality index (AQI), and motion detection. With sensor automation, the system adjusts temperature and AQI when high or medium spoilage risks are detected, reducing spoilage likelihood.
        """)
    
    for i, hall in enumerate(halls):
        with tabs[i]:
            try:
                st.subheader(f"{hall} ({processed_data[processed_data['hall'] == hall]['product'].iloc[0]})")
                hall_data = processed_data[processed_data['hall'] == hall]
                
                if hall_data.empty:
                    st.warning(f"⚠️ No data available for {hall} in the selected date range.")
                    continue
                
                st.markdown('<div class="summary-card">', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🌡️ Avg Temperature", f"{hall_data['avg_temp'].mean():.1f}°C", delta_color="inverse")
                with col2:
                    st.metric("💨 Avg AQI", f"{hall_data['avg_aqi'].mean():.0f}", delta_color="inverse")
                with col3:
                    total_violations = hall_data[['temp_violations', 'aqi_violations', 'motion_violations']].sum().sum()
                    st.metric("⚠️ Total Violations", f"{int(total_violations)}", delta_color="normal")
                st.markdown('</div>', unsafe_allow_html=True)
                
                with st.expander("📈 Daily Average Temperature and AQI", expanded=True):
                    product = hall_data['product'].iloc[0] if not hall_data['product'].empty else 'Unknown'
                    temp_threshold = 20 if product == 'Vegetables' else 4 if product == 'Meat' else 15
                    
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    fig.add_trace(go.Scatter(
                        x=hall_data['date'], y=hall_data['avg_temp'], name="Avg Temperature", 
                        line=dict(color="#FF7043"), 
                        hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}°C<br>Threshold: " + str(temp_threshold) + "°C"
                    ))
                    fig.add_trace(go.Scatter(
                        x=hall_data['date'], y=hall_data['avg_aqi'], name="Avg AQI", 
                        line=dict(color="#1E88E5"), yaxis="y2", 
                        hovertemplate="%{x|%Y-%m-%d}: %{y:.0f}<br>Threshold: 50"
                    ))
                    
                    fig.add_hline(y=temp_threshold, line_dash="dash", line_color="#E53935", annotation_text="Temp Threshold")
                    fig.add_hline(y=50, line_dash="dash", line_color="#E53935", annotation_text="AQI Threshold", secondary_y=True)
                    
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Temperature (°C)",
                        yaxis2_title="AQI",
                        height=400,
                        showlegend=True,
                        hovermode="x unified",
                        template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📊 Threshold Violations per Day", expanded=True):
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=hall_data['date'], y=hall_data['temp_violations'], name="Temperature Violations", 
                        marker_color="#FF7043", hovertemplate="%{x|%Y-%m-%d}: %{y} violations"
                    ))
                    fig.add_trace(go.Bar(
                        x=hall_data['date'], y=hall_data['aqi_violations'], name="AQI Violations", 
                        marker_color="#1E88E5", hovertemplate="%{x|%Y-%m-%d}: %{y} violations"
                    ))
                    fig.add_trace(go.Bar(
                        x=hall_data['date'], y=hall_data['motion_violations'], name="Motion Violations", 
                        marker_color="#43A047", hovertemplate="%{x|%Y-%m-%d}: %{y} violations"
                    ))
                    fig.update_layout(
                        barmode='stack',
                        xaxis_title="Date",
                        yaxis_title="Violation Count",
                        height=400,
                        showlegend=True,
                        hovermode="x unified",
                        template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("🥧 Predicted Spoilage Risk Distribution", expanded=True):
                    spoilage = hall_data[['Low', 'Medium', 'High']].sum().reset_index()
                    spoilage.columns = ['Risk', 'Count']
                    fig = px.pie(
                        spoilage, names='Risk', values='Count', color='Risk',
                        color_discrete_map={'Low': '#43A047', 'Medium': '#FF7043', 'High': '#E53935'},
                        hover_data=['Count']
                    )
                    fig.update_traces(
                        textposition='inside', textinfo='percent+label',
                        hovertemplate="%{label}: %{value} (%{percent})"
                    )
                    fig.update_layout(height=400, template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
                
                csv = hall_data.to_csv(index=False)
                st.download_button(
                    label=f"⬇️ Download {hall} Data",
                    data=csv,
                    file_name=f"{hall}_environment_data.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error processing data for {hall}: {str(e)}")
    
    with st.expander("🚨 Recent Alerts (Last 5 Days, All Halls)", expanded=True):
        try:
            recent_data = processed_data[processed_data['date'] >= pd.to_datetime('2025-04-25').date()]
            recent_data = recent_data[recent_data[['temp_violations', 'aqi_violations', 'motion_violations']].sum(axis=1) > 0]
        
            if recent_data.empty:
                st.info("No alerts found in the last 5 days.")
            else:
                recent_data['Violated Metrics'] = recent_data.apply(
                    lambda row: ', '.join([
                        f"Temperature ({row['avg_temp']:.1f}°C)" if row['temp_violations'] > 0 else '',
                        f"AQI ({row['avg_aqi']:.0f})" if row['aqi_violations'] > 0 else '',
                        'Motion Detected' if row['motion_violations'] > 0 else ''
                    ]).strip(', '), axis=1
                )
            
                recent_data['Suggestion'] = recent_data.apply(
                    lambda row: 'Adjust temperature, improve air filtration' if row['temp_violations'] > 0 and row['aqi_violations'] > 0
                    else 'Adjust temperature' if row['temp_violations'] > 0
                    else 'Improve air filtration' if row['aqi_violations'] > 0
                    else 'Limit human access', axis=1
                )
            
                recent_data['Risk Level'] = recent_data.apply(
                    lambda row: 'High' if row['High'] > 0
                    else 'Medium' if row['Medium'] > 0
                    else 'Low', axis=1
                )
            
                st.dataframe(
                    recent_data[['date', 'hall', 'Violated Metrics', 'Suggestion', 'Risk Level']].head(10).style.set_properties(**{
                        'text-align': 'center'
                    }).format({'date': lambda x: x.strftime('%Y-%m-%d')}),
                    use_container_width=True,
                    column_config={'Risk Level': st.column_config.TextColumn('Risk Level', help="Predicted spoilage risk level")},
                    hide_index=True
                )
        except Exception as e:
            st.error(f"Error displaying recent alerts: {str(e)}")

    with st.expander("📋 Conclusion", expanded=True):
        st.markdown("""
        This report provides insights into warehouse environmental conditions and spoilage risks. Upload your dataset to monitor and optimize conditions effectively.
        """)
        st.markdown("---")
        st.caption("📌 Generated by Streamlit for warehouse environment monitoring.")

if __name__ == "__main__":
    main()