# ============================================================================
# APLIKASI STREAMLIT - SIMULASI MONTE CARLO GEDUNG FITE
# ============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# 1. KONFIGURASI HALAMAN & STYLE
# ============================================================================
st.set_page_config(
    page_title="Simulasi Monte Carlo - Proyek Gedung FITE",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan yang lebih menarik
st.markdown("""
<style>
    /* Font & Background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #f8f9fa;
    }
    
    /* Header Style */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 0.5rem;
        background: -webkit-linear-gradient(45deg, #2c3e50, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .sub-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #34495e;
        margin-top: 2rem;
        border-left: 5px solid #3498db;
        padding-left: 15px;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f1f4f8 100%);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #e1e4e8;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2980b9;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Info Box */
    .info-box {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #3498db;
        margin-bottom: 1.5rem;
        color: #2c3e50;
    }
    
    /* Stage Card */
    .stage-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #27ae60;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    
    /* Sidebar */
    .sidebar-content {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
    }
    
    /* Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #3498db, #2980b9);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2980b9, #3498db);
        box-shadow: 0 4px 15px rgba(52, 152, 219, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# 2. KELAS PEMODELAN SISTEM (KONSTRUKSI)
# ============================================================================
class ProjectStage:
    """Kelas untuk memodelkan tahapan proyek konstruksi"""
    
    def __init__(self, name, base_params, risk_factors=None, dependencies=None):
        self.name = name
        self.optimistic = base_params['optimistic']
        self.most_likely = base_params['most_likely']
        self.pessimistic = base_params['pessimistic']
        self.risk_factors = risk_factors or {}
        self.dependencies = dependencies or []
        
    def sample_duration(self, n_simulations, risk_multiplier=1.0):
        """Sampling durasi dengan distribusi triangular dan faktor risiko"""
        base_duration = np.random.triangular(
            self.optimistic,
            self.most_likely,
            self.pessimistic,
            n_simulations
        )
        
        for risk_name, risk_params in self.risk_factors.items():
            if risk_params['type'] == 'discrete':
                probability = risk_params['probability']
                impact = risk_params['impact']
                risk_occurs = np.random.random(n_simulations) < probability
                base_duration = np.where(
                    risk_occurs,
                    base_duration * (1 + impact),
                    base_duration
                )
            elif risk_params['type'] == 'continuous':
                mean = risk_params['mean']
                std = risk_params['std']
                productivity_factor = np.random.normal(mean, std, n_simulations)
                base_duration = base_duration / np.clip(productivity_factor, 0.5, 1.5)
        
        return base_duration * risk_multiplier

class MonteCarloProjectSimulation:
    """Kelas untuk menjalankan simulasi Monte Carlo"""
    
    def __init__(self, stages_config, num_simulations=10000):
        self.stages_config = stages_config
        self.num_simulations = num_simulations
        self.stages = {}
        self.simulation_results = None
        self.initialize_stages()
        
    def initialize_stages(self):
        for stage_name, config in self.stages_config.items():
            self.stages[stage_name] = ProjectStage(
                name=stage_name,
                base_params=config['base_params'],
                risk_factors=config.get('risk_factors', {}),
                dependencies=config.get('dependencies', [])
            )
    
    def run_simulation(self):
        results = pd.DataFrame(index=range(self.num_simulations))
        
        for stage_name, stage in self.stages.items():
            results[stage_name] = stage.sample_duration(self.num_simulations)
        
        start_times = pd.DataFrame(index=range(self.num_simulations))
        end_times = pd.DataFrame(index=range(self.num_simulations))
        
        for stage_name in self.stages.keys():
            deps = self.stages[stage_name].dependencies
            
            if not deps:
                start_times[stage_name] = 0
            else:
                start_times[stage_name] = end_times[deps].max(axis=1)
            
            end_times[stage_name] = start_times[stage_name] + results[stage_name]
        
        results['Total_Duration'] = end_times.max(axis=1)
        
        for stage_name in self.stages.keys():
            results[f'{stage_name}_Finish'] = end_times[stage_name]
            results[f'{stage_name}_Start'] = start_times[stage_name]
        
        self.simulation_results = results
        return results
    
    def calculate_critical_path_probability(self):
        if self.simulation_results is None:
            raise ValueError("Run simulation first")
        
        critical_path_probs = {}
        total_duration = self.simulation_results['Total_Duration']
        
        for stage_name in self.stages.keys():
            stage_finish = self.simulation_results[f'{stage_name}_Finish']
            correlation = self.simulation_results[stage_name].corr(total_duration)
            is_critical = (stage_finish + 0.1) >= total_duration
            prob_critical = np.mean(is_critical)
            
            critical_path_probs[stage_name] = {
                'probability': prob_critical,
                'correlation': correlation,
                'avg_duration': self.simulation_results[stage_name].mean()
            }
        
        return pd.DataFrame(critical_path_probs).T
    
    def analyze_risk_contribution(self):
        if self.simulation_results is None:
            raise ValueError("Run simulation first")
        
        total_var = self.simulation_results['Total_Duration'].var()
        contributions = {}
        
        for stage_name in self.stages.keys():
            stage_var = self.simulation_results[stage_name].var()
            stage_covar = self.simulation_results[stage_name].cov(self.simulation_results['Total_Duration'])
            contribution = (stage_covar / total_var) * 100
            
            contributions[stage_name] = {
                'variance': stage_var,
                'contribution_percent': contribution,
                'std_dev': np.sqrt(stage_var)
            }
        
        return pd.DataFrame(contributions).T

# ============================================================================
# 3. KONFIGURASI STUDI KASUS (GEDUNG FITE)
# ============================================================================
def get_default_config():
    return {
        "Persiapan_Lahan": {
            "base_params": {"optimistic": 1, "most_likely": 2, "pessimistic": 3},
            "risk_factors": {
                "cuaca_awal": {"type": "discrete", "probability": 0.2, "impact": 0.3}
            }
        },
        "Pondasi_Dasar": {
            "base_params": {"optimistic": 2, "most_likely": 3, "pessimistic": 5},
            "risk_factors": {
                "kondisi_tanah": {"type": "continuous", "mean": 1.0, "std": 0.2}
            },
            "dependencies": ["Persiapan_Lahan"]
        },
        "Struktur_Beton": {
            "base_params": {"optimistic": 4, "most_likely": 6, "pessimistic": 9},
            "risk_factors": {
                "keterlambatan_material": {"type": "discrete", "probability": 0.3, "impact": 0.2}
            },
            "dependencies": ["Pondasi_Dasar"]
        },
        "Arsitektur_Dinding": {
            "base_params": {"optimistic": 3, "most_likely": 5, "pessimistic": 7},
            "risk_factors": {
                "perubahan_desain": {"type": "discrete", "probability": 0.25, "impact": 0.15}
            },
            "dependencies": ["Struktur_Beton"]
        },
        "MEP_Instalasi": {
            "base_params": {"optimistic": 2, "most_likely": 3, "pessimistic": 5},
            "risk_factors": {
                "kompleksitas_sistem": {"type": "continuous", "mean": 1.0, "std": 0.25}
            },
            "dependencies": ["Arsitektur_Dinding"]
        },
        "Finishing_Interior": {
            "base_params": {"optimistic": 3, "most_likely": 4, "pessimistic": 6},
            "risk_factors": {
                "ketersediaan_tukang": {"type": "continuous", "mean": 1.0, "std": 0.3}
            },
            "dependencies": ["MEP_Instalasi"]
        },
        "Instalasi_Laboratorium": {
            "base_params": {"optimistic": 2, "most_likely": 3, "pessimistic": 5},
            "risk_factors": {
                "import_alat": {"type": "discrete", "probability": 0.4, "impact": 0.3}
            },
            "dependencies": ["Finishing_Interior"]
        },
        "Serah_Terima": {
            "base_params": {"optimistic": 0.5, "most_likely": 1, "pessimistic": 2},
            "risk_factors": {},
            "dependencies": ["Instalasi_Laboratorium"]
        }
    }

# ============================================================================
# 4. FUNGSI VISUALISASI PLOTLY (ENHANCED)
# ============================================================================
def create_distribution_plot(results):
    total_duration = results['Total_Duration']
    mean_duration = total_duration.mean()
    median_duration = np.median(total_duration)
    ci_80 = np.percentile(total_duration, [10, 90])
    ci_95 = np.percentile(total_duration, [2.5, 97.5])
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=total_duration, nbinsx=50, name='Distribusi Durasi',
        marker_color='#3498db', opacity=0.7, histnorm='probability density'
    ))
    fig.add_vline(x=mean_duration, line_dash="dash", line_color="#e74c3c", annotation_text=f"Mean: {mean_duration:.2f} Bulan")
    fig.add_vline(x=median_duration, line_dash="dash", line_color="#27ae60", annotation_text=f"Median: {median_duration:.2f} Bulan")
    fig.add_vrect(x0=ci_80[0], x1=ci_80[1], fillcolor="#f1c40f", opacity=0.2, annotation_text="80% CI", line_width=0)
    
    fig.update_layout(
        title='Distribusi Durasi Total Proyek (Bulan)',
        xaxis_title='Durasi (Bulan)', yaxis_title='Densitas Probabilitas',
        template='plotly_white', height=500, showlegend=True
    )
    return fig, {'mean': mean_duration, 'median': median_duration, 'ci_80': ci_80, 'ci_95': ci_95}

def create_completion_probability_plot(results):
    deadlines = np.arange(10, 30, 0.5)
    completion_probs = [np.mean(results['Total_Duration'] <= dl) for dl in deadlines]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=deadlines, y=completion_probs, mode='lines', name='Probabilitas Selesai',
        line=dict(color='#2980b9', width=3), fill='tozeroy', fillcolor='rgba(41, 128, 185, 0.2)'
    ))
    
    key_deadlines = [16, 20, 24]
    for dl in key_deadlines:
        idx = np.argmin(np.abs(deadlines - dl))
        prob = completion_probs[idx]
        fig.add_trace(go.Scatter(
            x=[dl], y=[prob], mode='markers+text',
            marker=dict(size=12, color='#e74c3c'),
            text=[f'{prob:.1%}'], textposition="top center", showlegend=False, name=f'Deadline {dl} Bulan'
        ))
        fig.add_vline(x=dl, line_dash="dot", line_color="#e74c3c", opacity=0.5)
    
    fig.update_layout(
        title='Kurva Probabilitas Penyelesaian Proyek',
        xaxis_title='Deadline (Bulan)', yaxis_title='Probabilitas Selesai Tepat Waktu',
        template='plotly_white', height=500, xaxis_range=[10, 30], yaxis_range=[0, 1.05]
    )
    return fig

def create_critical_path_plot(critical_analysis):
    critical_analysis = critical_analysis.sort_values('probability', ascending=True)
    colors = ['#e74c3c' if p > 0.7 else '#3498db' for p in critical_analysis['probability']]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=[s.replace('_', ' ') for s in critical_analysis.index],
        x=critical_analysis['probability'], orientation='h',
        marker_color=colors, text=[f'{p:.1%}' for p in critical_analysis['probability']],
        textposition='auto'
    ))
    fig.update_layout(
        title='Analisis Critical Path per Tahapan',
        xaxis_title='Probabilitas Menjadi Critical Path',
        template='plotly_white', height=600, xaxis_range=[0, 1.05]
    )
    return fig

def create_risk_contribution_plot(risk_contrib):
    risk_contrib = risk_contrib.sort_values('contribution_percent', ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[n.replace('_', ' ') for n in risk_contrib.index],
        y=risk_contrib['contribution_percent'],
        marker_color=px.colors.qualitative.Set2,
        text=[f'{c:.1f}%' for c in risk_contrib['contribution_percent']],
        textposition='auto'
    ))
    fig.update_layout(
        title='Kontribusi Risiko per Tahapan terhadap Variabilitas',
        yaxis_title='Kontribusi (%)', template='plotly_white', height=500
    )
    return fig

# ============================================================================
# 5. APLIKASI UTAMA STREAMLIT
# ============================================================================
def main():
    # Header
    st.markdown('<h1 class="main-header">🏗️ Simulasi Monte Carlo: Proyek Gedung FITE</h1>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="text-align: center; color: #7f8c8d; margin-bottom: 2rem;">
        Modul Praktikum 5 | <b>11S25005_JECSON PANJAITAN</b> | Tahun: 2026
    </div>
    """, unsafe_allow_html=True)

    # Info Box
    st.markdown("""
    <div class="info-box">
        <b>📋 Deskripsi Studi Kasus:</b><br>
        Simulasi estimasi waktu pembangunan Gedung Fakultas Informatika & Teknik Elektro (FITE) 5 Lantai. 
        Model ini memperhitungkan ketidakpastian cuaca, material, desain, dan produktivitas pekerja 
        untuk menghasilkan estimasi durasi yang probabilistik.
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Configuration
    with st.sidebar:
        st.markdown('<h2 class="sub-header" style="margin-top:0;">⚙️ Konfigurasi</h2>', unsafe_allow_html=True)
        
        num_simulations = st.slider('Jumlah Iterasi Simulasi', 1000, 50000, 20000, 1000)
        st.markdown("---")
        st.markdown("**📋 Parameter Tahapan (Bulan)**")
        
        default_config = get_default_config()
        edited_config = {}
        
        for stage_name, config in default_config.items():
            with st.expander(f"🏗️ {stage_name.replace('_', ' ')}"):
                opt = st.number_input("Optimistic", value=config['base_params']['optimistic'], key=f"opt_{stage_name}")
                ml = st.number_input("Most Likely", value=config['base_params']['most_likely'], key=f"ml_{stage_name}")
                pes = st.number_input("Pessimistic", value=config['base_params']['pessimistic'], key=f"pes_{stage_name}")
                
                edited_config[stage_name] = config.copy()
                edited_config[stage_name]['base_params'] = {
                    'optimistic': opt, 'most_likely': ml, 'pessimistic': pes
                }
        
        run_btn = st.button("🚀 Jalankan Simulasi", type="primary", use_container_width=True)
        
        st.markdown("---")
        st.info("💡 **Tips:** Increasing iterations improves accuracy but takes longer.")

    # Session State
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'simulator' not in st.session_state:
        st.session_state.simulator = None

    # Run Simulation
    if run_btn:
        with st.spinner('🔄 Sedang menjalankan simulasi Monte Carlo...'):
            simulator = MonteCarloProjectSimulation(stages_config=edited_config, num_simulations=num_simulations)
            results = simulator.run_simulation()
            st.session_state.results = results
            st.session_state.simulator = simulator
            st.success(f'✅ Simulasi selesai! {num_simulations:,} iterasi berhasil.')

    # Display Results
    if st.session_state.results is not None:
        results = st.session_state.results
        simulator = st.session_state.simulator
        total_duration = results['Total_Duration']
        mean_dur = total_duration.mean()
        median_dur = np.median(total_duration)
        ci_80 = np.percentile(total_duration, [10, 90])
        ci_95 = np.percentile(total_duration, [2.5, 97.5])

        # 1. Key Metrics
        st.markdown('<h2 class="sub-header">📊 Statistik Utama Proyek</h2>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Rata-Rata Durasi</div>
                <div class="metric-value">{mean_dur:.2f}</div>
                <div style="font-size:0.8rem; color:#7f8c8d;">Bulan</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Median Durasi</div>
                <div class="metric-value">{median_dur:.2f}</div>
                <div style="font-size:0.8rem; color:#7f8c8d;">Bulan</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">80% Confidence</div>
                <div class="metric-value">{ci_80[0]:.1f} - {ci_80[1]:.1f}</div>
                <div style="font-size:0.8rem; color:#7f8c8d;">Bulan</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">95% Confidence</div>
                <div class="metric-value">{ci_95[0]:.1f} - {ci_95[1]:.1f}</div>
                <div style="font-size:0.8rem; color:#7f8c8d;">Bulan</div>
            </div>
            """, unsafe_allow_html=True)

        # 2. Visualizations Tabs
        st.markdown('<h2 class="sub-header">📈 Visualisasi Analisis</h2>', unsafe_allow_html=True)
        tab1, tab2, tab3, tab4 = st.tabs(["📉 Distribusi Durasi", "🎯 Probabilitas Deadline", "🔍 Critical Path", "⚠️ Analisis Risiko"])
        
        with tab1:
            fig_dist, _ = create_distribution_plot(results)
            st.plotly_chart(fig_dist, use_container_width=True)
            
        with tab2:
            fig_prob = create_completion_probability_plot(results)
            st.plotly_chart(fig_prob, use_container_width=True)
            
            # Deadline Analysis Specific
            st.markdown("**📅 Analisis Skenario Deadline (Studi Kasus)**")
            d_cols = st.columns(3)
            deadlines = [16, 20, 24]
            for i, dl in enumerate(deadlines):
                prob = np.mean(total_duration <= dl)
                risk = "🟢 Aman" if prob > 0.8 else "🟡 Waspada" if prob > 0.5 else "🔴 Berisiko"
                with d_cols[i]:
                    st.metric(label=f"Deadline {dl} Bulan", value=f"{prob:.1%}", delta=risk)

        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                crit_analysis = simulator.calculate_critical_path_probability()
                fig_crit = create_critical_path_plot(crit_analysis)
                st.plotly_chart(fig_crit, use_container_width=True)
            with c2:
                st.markdown("**🏗️ Detail Tahapan Kritis**")
                st.dataframe(crit_analysis.sort_values('probability', ascending=False).style.format({
                    'probability': '{:.2%}', 'correlation': '{:.2f}', 'avg_duration': '{:.2f}'
                }), use_container_width=True)

        with tab4:
            c1, c2 = st.columns(2)
            with c1:
                risk_contrib = simulator.analyze_risk_contribution()
                fig_risk = create_risk_contribution_plot(risk_contrib)
                st.plotly_chart(fig_risk, use_container_width=True)
            with c2:
                st.markdown("**⚠️ Rekomendasi Mitigasi Risiko**")
                top_risks = risk_contrib.sort_values('contribution_percent', ascending=False).head(3)
                for idx, row in top_risks.iterrows():
                    st.warning(f"**{idx.replace('_', ' ')}**: Kontribusi {row['contribution_percent']:.1f}% terhadap variabilitas. Perlu pengawasan ketat.")

        # 3. Resource Optimization
        st.markdown('<h2 class="sub-header">👷 Analisis Penambahan Resource</h2>', unsafe_allow_html=True)
        col_res1, col_res2 = st.columns([2, 1])
        
        with col_res1:
            target_stage = st.selectbox("Pilih Tahapan untuk Optimasi", list(simulator.stages.keys()))
            resource_gain = st.slider("Estimasi Peningkatan Produktivitas (%)", 5, 50, 20)
            
            if st.button("Hitung Dampak Optimasi"):
                baseline_mean = results['Total_Duration'].mean()
                improvement_factor = 1 - (resource_gain / 100)
                avg_reduction = results[target_stage].mean() * (resource_gain/100) * 0.5
                
                st.success(f"Estimasi pengurangan durasi total: ±{avg_reduction:.2f} Bulan")
                st.info(f"Biaya tambahan perlu dihitung berdasarkan harga satuan pekerja/alat.")
        
        with col_res2:
            st.markdown("""
            <div class="info-box" style="font-size:0.9rem;">
                <b>Strategi Optimasi:</b><br>
                1. Tambah shift kerja pada tahap Struktur.<br>
                2. Pre-order material untuk tahap MEP.<br>
                3. Gunakan alat berat tambahan untuk Persiapan Lahan.
            </div>
            """, unsafe_allow_html=True)

        # 4. Download Data
        st.markdown("---")
        csv = results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Data Simulasi (CSV)",
            data=csv,
            file_name='simulasi_gedung_fite.csv',
            mime='text/csv',
        )

    else:
        st.markdown("""
        <div style="text-align: center; padding: 5rem; background-color: #ffffff; border-radius: 15px; border: 2px dashed #bdc3c7;">
            <h3 style="color: #7f8c8d;">👈 Silakan konfigurasi parameter di sidebar kiri</h3>
            <p style="color: #95a5a6;">Kemudian klik tombol <b>"Jalankan Simulasi"</b> untuk melihat hasil analisis.</p>
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="text-align: center; margin-top: 3rem; color: #95a5a6; font-size: 0.8rem;">
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()