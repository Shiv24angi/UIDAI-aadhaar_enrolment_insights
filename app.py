import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import zipfile
import os
import glob
from datetime import datetime
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# GLOBAL THEME & STYLE
# -------------------------------
sns.set_theme(style="whitegrid")
PRIMARY_COLOR = "#1f77b4"
SECONDARY_COLOR = "#2ca02c"
ACCENT_COLOR = "#17becf"

# --- 1. DATA INGESTION & ZIP HANDLING ---
class AadhaarDataProcessor:
    def __init__(self, enrolment_zip, demographic_zip, biometric_zip):
        self.zip_files = {
            'enrolment': enrolment_zip,
            'demographic': demographic_zip,
            'biometric': biometric_zip
        }
        self.extract_path = "aadhaar_data_extracted"
        self.diagnostic_info = {}
        
    def extract_and_load(self):
        """Extracts ZIP files and loads CSVs into DataFrames with automated header detection."""
        if not os.path.exists(self.extract_path):
            os.makedirs(self.extract_path)
            
        dfs = {}
        for key, path in self.zip_files.items():
            try:
                if not os.path.exists(path):
                    dfs[key] = self._generate_dummy_for_key(key)
                    self.diagnostic_info[key] = "File not found - Using Dummy Data"
                    continue

                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(self.extract_path)
                
                csv_files = glob.glob(f"{self.extract_path}/**/*.csv", recursive=True)
                if not csv_files:
                    dfs[key] = self._generate_dummy_for_key(key)
                    self.diagnostic_info[key] = "No CSV in ZIP - Using Dummy Data"
                    continue
                
                relevant_csv = [f for f in csv_files if key in f.lower() or 'data' in f.lower()][0]
                df = pd.read_csv(relevant_csv)
                
                # Diagnostic storage
                self.diagnostic_info[key] = {
                    "original_columns": df.columns.tolist(),
                    "row_count": len(df)
                }
                
                df.columns = df.columns.str.strip().str.lower()
                dfs[key] = df
                
            except Exception as e:
                self.diagnostic_info[key] = f"Error: {str(e)}"
                dfs[key] = self._generate_dummy_for_key(key)
        
        return self._merge_datasets(dfs)

    def _merge_datasets(self, dfs):
        """Standardizes, aggregates, and merges datasets efficiently."""
        
        def unify_and_aggregate(df, tag):
            # Targeted mapping based on your specific CSV headers
            mapping = {
                'state': 'State',
                'date': 'Date',
                'pincode': 'Pincode',
                'district': 'District',
                # Enrolment specific headers
                'age_0_5': f'Age_0_5_{tag}',
                'age_5_17': f'Age_5_17_{tag}',
                'age_18_greater': f'Age_18_Plus_{tag}',
                # Demographic specific headers
                'demo_age_5_17': f'Age_5_17_{tag}',
                'demo_age_17_': f'Age_18_Plus_{tag}',
                # Biometric specific headers
                'bio_age_5_17': f'Age_5_17_{tag}',
                'bio_age_17_': f'Age_18_Plus_{tag}',
            }
            
            df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
            
            age_cols = [c for c in df.columns if 'Age_' in c]
            for col in age_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            
            group_keys = [k for k in ['State', 'Date', 'Pincode', 'District'] if k in df.columns]
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c not in group_keys]
            
            if not group_keys:
                return pd.DataFrame([df[numeric_cols].sum()])
                
            return df.groupby(group_keys, as_index=False)[numeric_cols].sum()

        processed_dfs = {key: unify_and_aggregate(dfs[key], key) for key in dfs}
        common_keys = ['State', 'Date', 'Pincode', 'District']
        merge_keys = list(set(common_keys).intersection(set(processed_dfs['enrolment'].columns)))
        
        try:
            final_df = processed_dfs['enrolment']
            if 'demographic' in processed_dfs:
                final_df = pd.merge(final_df, processed_dfs['demographic'], on=merge_keys, how='outer')
            if 'biometric' in processed_dfs:
                final_df = pd.merge(final_df, processed_dfs['biometric'], on=merge_keys, how='outer')
            return final_df.fillna(0)
        except Exception:
            return pd.concat(list(processed_dfs.values()), axis=0, sort=False).fillna(0)

    def _generate_dummy_for_key(self, key):
        dates = pd.date_range(start='2025-01-01', periods=6, freq='ME')
        states = ['Maharashtra', 'Uttar Pradesh', 'Karnataka', 'Tamil Nadu', 'Bihar']
        data = []
        for s in states:
            for dt in dates:
                data.append({
                    'State': s, 'Date': dt, 'Pincode': 400001, 'District': 'Central',
                    f'Age_0_5_{key}': np.random.randint(500, 1500),
                    f'Age_5_17_{key}': np.random.randint(1000, 3000),
                    f'Age_18_Plus_{key}': np.random.randint(2000, 5000)
                })
        return pd.DataFrame(data)

# --- 2. ANALYTICS ENGINE ---
class AadhaarInsightEngine:
    def __init__(self, df):
        self.df = df

    def run_analysis(self):
        """Computes metrics for multi-dimensional insights."""
        exclude = ['State', 'Date', 'Pincode', 'District']
        num_cols = [c for c in self.df.columns if c not in exclude and pd.api.types.is_numeric_dtype(self.df[c])]
        self.df['Total_Activity'] = self.df[num_cols].sum(axis=1)

        demo_cols = [c for c in self.df.columns if '_demographic' in c.lower() or '_biometric' in c.lower()]
        enrol_cols = [c for c in self.df.columns if '_enrolment' in c.lower()]
        
        self.df['Update_Load'] = self.df[demo_cols].sum(axis=1)
        self.df['Enrol_Base'] = self.df[enrol_cols].sum(axis=1)
        self.df['Stress_Ratio'] = self.df['Update_Load'] / (self.df['Enrol_Base'] + 1)
        
        return self.df

# --- 3. CACHED DATA PIPELINE ---
@st.cache_data(show_spinner="Extracting and Processing UIDAI Datasets...")
def get_analyzed_data(enrol_zip, demo_zip, bio_zip):
    print(f"Running data pipeline at {datetime.now().strftime('%H:%M:%S')}")
    processor = AadhaarDataProcessor(enrol_zip, demo_zip, bio_zip)
    raw_df = processor.extract_and_load()
    engine = AadhaarInsightEngine(raw_df)
    return engine.run_analysis(), processor.diagnostic_info

# --- 4. STREAMLIT INTERFACE ---
def run_dashboard(df, diagnostic_info):
    try:
        st.set_page_config(page_title="Aadhaar Insight System", layout="wide")
    except: pass
    
    st.markdown(f"""
        <div style="background-color:#f8f9fa; padding: 20px; border-radius: 10px; border-left: 5px solid {PRIMARY_COLOR}; margin-bottom: 25px;">
            <h1 style="color:{PRIMARY_COLOR}; margin: 0;">Aadhaar Enrolment & Update Insight System</h1>
            <p style="color:grey; font-size: 1.1em;">Advanced Societal Trends Analysis & Operational Intelligence (UIDAI Snapshot 2025)</p>
        </div>
    """, unsafe_allow_html=True)

    # -------------------------------
    # DIAGNOSTICS (Optional Expander)
    # -------------------------------
    with st.expander("🛠️ Data Diagnostics (Verify Column Mapping)"):
        st.write("If charts look empty, ensure your ZIP CSVs match these mapped headers:")
        st.json(diagnostic_info)

    # -------------------------------
    # KPI DASHBOARD
    # -------------------------------
    st.markdown("### 📊 National Identity Metrics")
    total_activity = df['Total_Activity'].sum()
    total_enrol = df['Enrol_Base'].sum()
    
    try:
        if not df.empty and 'State' in df.columns:
            top_state = df.groupby('State')['Total_Activity'].sum().idxmax()
        else:
            top_state = "Data Missing"
    except:
        top_state = "N/A"
    
    # # Robust calculation of child share (0-5) across all relevant columns
    # # We look for enrolment tag to ensure we aren't mixing up updates with new enrolments
    # child_enr_cols = [c for c in df.columns if 'age_0_5_enrolment' in c.lower()]
    # child_sum = df[child_enr_cols].sum().sum() if child_enr_cols else 0
    
    # # Check if total_enrol is greater than 0 to avoid ZeroDivisionError
    # # or displaying 0.00% if data is simply missing
    # if total_enrol > 0:
    #     child_share = (child_sum / total_enrol * 100)
    #     child_share_display = f"{child_share:.2f}%"
    # else:
    #     child_share_display = "Data Missing"

    k1, k2, k3 = st.columns(3)
    k1.metric("Total System Volume", f"{total_activity:,.0f}")
    k2.metric("Highest Demand State", top_state)
    # k3.metric("0–5 Child Share (Enrolment)", child_share_display)

    st.divider()

    # -------------------------------
    # AUTO-GENERATED INSIGHT
    # -------------------------------
    upd_age_cols = [c for c in df.columns if ('_demographic' in c.lower() or '_biometric' in c.lower()) and 'Age_' in c]
    if upd_age_cols:
        upd_sums = df[upd_age_cols].sum()
        highest_update_age_raw = upd_sums.idxmax()
        friendly_age_parts = highest_update_age_raw.split('_')[1:3]
        friendly_age_str = "-".join(friendly_age_parts).replace('Plus', '+').replace('0-5', '0-5').replace('5-17', '5-17')
        
        st.info(f"🧠 **System Intelligence:** The **{friendly_age_str}** cohort is currently generating the highest maintenance volume. This signals a phase of high data correction or mandatory biometric re-validation.")

    # -------------------------------
    # 1. SPATIAL ACTIVITY INTENSITY
    # -------------------------------
    st.markdown("## 1. Spatial Activity Intensity")
    col_map, col_map_text = st.columns([2, 1])
    
    with col_map:
        fig_tree = px.treemap(df, path=['State', 'District'], values='Total_Activity',
                            color='Total_Activity', color_continuous_scale='RdYlGn_r',
                            template='plotly_white')
        st.plotly_chart(fig_tree, width='stretch')
        
    with col_map_text:
        st.markdown(f"""
        ### Spatial Intelligence Insight
        - **Demand Hotspots:** Large, deep-red blocks identify specific districts where service pressure is critical.
        - **Societal Trend:** Urban clusters typically dominate this view, reflecting high residency requirements and migration hubs.
        - **Anomaly Detection:** If rural districts show larger blocks than urban neighbors, it signals a successful grassroots drive.
        - **Strategic Recommendation:** Deploy mobile vans to the top 5% of identified districts.
        """)

    st.divider()

    # -------------------------------
    # ENROLMENT COVERAGE ANALYSIS
    # -------------------------------
    st.markdown("## 2. Enrolment Coverage Analysis")
    available_states = sorted(df['State'].unique()) if 'State' in df.columns else []
    
    if available_states:
        selected_state = st.selectbox("Select a State for Detailed View", available_states)
        state_df = df[df['State'] == selected_state]
        
        enr_cols = [c for c in df.columns if '_enrolment' in c.lower() and 'Age_' in c]
        if enr_cols:
            enr_summary = state_df[enr_cols].sum().reset_index()
            enr_summary.columns = ['Age Group', 'Count']
            # Clean labels to use standard ranges
            enr_summary['Age Group'] = enr_summary['Age Group'].str.replace('_enrolment', '').str.replace('Age_', '').str.replace('_', '-').replace('18-Plus', '18+').replace('0-5', '0-5').replace('5-17', '5-17')
            
            # Sort age groups logically
            age_order = {'0-5': 0, '5-17': 1, '18+': 2}
            enr_summary['sort'] = enr_summary['Age Group'].map(age_order)
            enr_summary = enr_summary.sort_values('sort')

            col1, col2 = st.columns([1.2, 1])
            with col1:
                fig, ax = plt.subplots(figsize=(8, 5))
                palette_colors = [PRIMARY_COLOR, ACCENT_COLOR, SECONDARY_COLOR]
                sns.barplot(
                    data=enr_summary,
                    x="Age Group",
                    y="Count",
                    hue="Age Group",
                    palette=palette_colors[:len(enr_summary)],
                    legend=False,
                    ax=ax
                )
                ax.set_title(f"Enrolment Distribution – {selected_state}", fontsize=14, fontweight='bold')
                ax.set_ylabel("Total Enrolments")
                st.pyplot(fig)
            with col2:
                st.markdown(f"""
                ### Demographic Insights for {selected_state}
                • **0–5 years:** Represents the 'New Entrant' funnel. High activity here confirms efficient integration with hospital birth registration systems.  
                • **5–17 years:** **Critical School-Linked Enrolment.** Aadhaar is mandatory for scholarships and school board exams.  
                • **18+ years:** Mature coverage segment. Significant volume here indicates migration-linked first-time captures or previously excluded demographics joining the grid.
                """)
        else:
            st.warning("Enrolment age data not found.")
    else:
        st.warning("No state data available for coverage analysis.")

    st.divider()

    # -------------------------------
    # DEMOGRAPHIC UPDATE PATTERNS
    # -------------------------------
    st.markdown("## 3. Demographic Update Patterns")
    
    if upd_age_cols:
        upd_summary = df[upd_age_cols].sum().reset_index()
        upd_summary.columns = ['Age Group', 'Count']
        # Clean labels to use standard ranges
        upd_summary['Age Group'] = upd_summary['Age Group'].str.replace('_demographic', '').str.replace('_biometric', '').str.replace('Age_', '').str.replace('_', '-').replace('18-Plus', '18+').replace('0-5', '0-5').replace('5-17', '5-17')
        upd_summary = upd_summary.groupby('Age Group')['Count'].sum().reset_index()
        
        # Sort age groups logically
        age_order_upd = {'0-5': 0, '5-17': 1, '18+': 2}
        upd_summary['sort'] = upd_summary['Age Group'].map(age_order_upd)
        upd_summary = upd_summary.sort_values('sort')

        col3, col4 = st.columns([1, 1.2])
        with col3:
            fig_upd, ax_upd = plt.subplots(figsize=(8, 5))
            palette_upd = [ACCENT_COLOR, PRIMARY_COLOR, SECONDARY_COLOR]
            sns.barplot(
                data=upd_summary,
                x="Age Group",
                y="Count",
                hue="Age Group",
                palette=palette_upd[:len(upd_summary)],
                legend=False,
                ax=ax_upd
            )
            ax_upd.set_title("National Demographic Updates by Age Group", fontsize=14, fontweight='bold')
            ax_upd.set_ylabel("Total Updates")
            st.pyplot(fig_upd)
        with col4:
            st.markdown("""
            ### Operational Lifecycle Insights
            • **5–17 years:** **High-Correction Segment.** This cohort undergoes biometric re-validation (at ages 5 and 15) and data corrections (DOB/Name) before major exams.  
            • **18+ years:** **Socio-Economic Mobility Segment.** Updates are predominantly driven by address changes for work/marriage and mobile number linking.  
            • **Strategic Forecast:** High address update volume acts as a proxy for tracking migration waves.
            """)

    st.divider()

    # -------------------------------
    # NORMALIZED METRIC: STRESS INDICATOR
    # -------------------------------
    st.markdown("## 4. System Stress & Risk Classification")
    
    if not df.empty and 'District' in df.columns:
        dist_metrics = df.groupby('District').agg({'Update_Load': 'sum', 'Enrol_Base': 'sum'}).reset_index()
        dist_metrics['Ratio'] = dist_metrics['Update_Load'] / (dist_metrics['Enrol_Base'] + 1)
        
        mean_ratio = dist_metrics['Ratio'].mean()
        std_ratio = dist_metrics['Ratio'].std()
        high_stress_districts = dist_metrics[dist_metrics['Ratio'] > (mean_ratio + std_ratio)]

        st.warning(f"🔴 **High-Stress Threshold Breached:** **{len(high_stress_districts)} districts** show update loads significantly above the national average.")

        state_ratio = df.groupby('State')['Stress_Ratio'].mean().dropna() if 'State' in df.columns else pd.Series()
        if not state_ratio.empty:
            s_mean = state_ratio.mean()
            s_std = state_ratio.std()

            green = state_ratio[state_ratio < (s_mean - s_std)].index.tolist()
            red = state_ratio[state_ratio > (s_mean + s_std)].index.tolist()
            yellow = [s for s in state_ratio.index if s not in green and s not in red]

            col_g, col_y, col_r = st.columns(3)
            with col_g:
                st.success(f"### 🟢 Stable ({len(green)})\n" + ", ".join(green) if green else "None")
            with col_y:
                st.warning(f"### 🟡 Monitor ({len(yellow)})\n" + ", ".join(yellow) if yellow else "None")
            with col_r:
                st.error(f"### 🔴 High Stress ({len(red)})\n" + ", ".join(red) if red else "None")
        else:
            st.info("State-level risk analysis unavailable.")
    else:
        st.info("System stress analysis requires District and State level data.")

    st.divider()

    # -------------------------------
    # DISTRICT-LEVEL ANOMALY DETECTION
    # -------------------------------
    st.markdown("## 5. District-Level Anomaly Detection")
    if not df.empty and 'District' in df.columns:
        col_ano, col_ano_text = st.columns([1.5, 1])
        
        with col_ano:
            fig_ano = px.scatter(dist_metrics, x='Enrol_Base', y='Update_Load', hover_name='District',
                                size='Update_Load', title="Update Pressure vs Enrolment Base",
                                template='plotly_white', color_discrete_sequence=[PRIMARY_COLOR])
            st.plotly_chart(fig_ano, width='stretch')
        
        with col_ano_text:
            st.error("""
            **Anomaly Insight:**
            - **Vertical Outliers:** Districts in the top-left are 'Update Sinks'. They handle maintenance with minimal growth.
            - **Operational Solution:** These districts require 'Priority Correction Windows' and AI-based pre-validation.
            """)
    else:
        st.info("Anomaly detection unavailable without District data.")

    # -------------------------------
    # SOLUTIONS & RECOMMENDATIONS
    # -------------------------------
    st.markdown("## 💡 System Improvement Roadmap")
    c1, c2 = st.columns(2)
    with c1:
        st.info("""
        **Short-Term (Operational)**
        - Deploy **Mobile Update Units** in 'Red' category states.
        - Schedule **School-Based Camps** pre-exam for the 5-17 cohort.
        """)
    with c2:
        st.info("""
        **Long-Term (Policy)**
        - **Birth Integration:** Link Aadhaar directly with birth registration.
        - **Migration Portability:** Automate address updates for migrant laborers.
        """)

    st.markdown("""
    ---
    **Ethical Statement:** This system utilizes aggregated, non-identifiable UIDAI data for inclusive, policy-safe decision support. 
    """)

# --- 5. MAIN ---
def main():
    # Use the cached pipeline
    analyzed_df, diagnostic_info = get_analyzed_data(
        enrol_zip='enrolment_data.zip',
        demo_zip='demographic_updates.zip',
        bio_zip='biometric_updates.zip'
    )
    
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is not None:
        run_dashboard(analyzed_df, diagnostic_info)
    else:
        print("\nSUMMARY STATISTICS")
        print(f"Total Activity: {analyzed_df['Total_Activity'].sum()}")

if __name__ == "__main__":
    main()