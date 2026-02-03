import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from io import BytesIO
from datetime import datetime

st.set_page_config(
    page_title="SmartMarket Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_leads(file) -> pd.DataFrame:
    try:
        df = pd.read_csv(file)
        return df
    except Exception as e:
        st.error(f"Erreur lors du chargement du fichier leads: {str(e)}")
        return None

@st.cache_data
def load_campaigns(file) -> pd.DataFrame:
    try:
        data = json.load(file)
        df = pd.DataFrame(data)
        return df
    except Exception as e:
        st.error(f"Erreur lors du chargement du fichier campaigns: {str(e)}")
        return None

@st.cache_data
def load_crm(file) -> pd.DataFrame:
    try:
        df = pd.read_excel(file, engine='openpyxl')
        return df
    except Exception as e:
        st.error(f"Erreur lors du chargement du fichier CRM: {str(e)}")
        return None

def validate_schema(df: pd.DataFrame, required_columns: list, df_name: str) -> tuple:
    errors = []
    
    if df is None:
        return False, [f"Le fichier {df_name} n'a pas pu être chargé."]
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        errors.append(f"[ERREUR] {df_name}: Colonnes manquantes: {', '.join(missing_cols)}")
    
    present_cols = [col for col in required_columns if col in df.columns]
    for col in present_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            errors.append(f"[ATTENTION] {df_name}: {null_count} valeur(s) manquante(s) dans '{col}'")
    
    is_valid = len([e for e in errors if e.startswith("[ERREUR]")]) == 0
    return is_valid, errors

def validate_all_schemas(leads_df, campaigns_df, crm_df) -> tuple:
    all_errors = []
    all_valid = True
    
    leads_required = ['lead_id', 'date', 'channel', 'device']
    campaigns_required = ['campaign_id', 'channel', 'cost', 'impressions', 'clicks', 'conversions']
    crm_required = ['lead_id', 'company_size', 'sector', 'region', 'status']
    
    valid, errors = validate_schema(leads_df, leads_required, "Leads")
    all_valid = all_valid and valid
    all_errors.extend(errors)
    
    valid, errors = validate_schema(campaigns_df, campaigns_required, "Campaigns")
    all_valid = all_valid and valid
    all_errors.extend(errors)
    
    valid, errors = validate_schema(crm_df, crm_required, "CRM")
    all_valid = all_valid and valid
    all_errors.extend(errors)
    
    return all_valid, all_errors

def apply_filters(leads_df: pd.DataFrame, selected_months: list = None, 
                  date_range: tuple = None) -> pd.DataFrame:
    df = leads_df.copy()
    
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year_month'] = df['date'].dt.to_period('M').astype(str)
    
    if selected_months:
        df = df[df['year_month'].isin(selected_months)]
    elif date_range:
        start_date, end_date = date_range
        df = df[(df['date'] >= pd.to_datetime(start_date)) & 
                (df['date'] <= pd.to_datetime(end_date))]
    
    return df

def merge_data(leads_df: pd.DataFrame, crm_df: pd.DataFrame, 
               campaigns_df: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(leads_df, crm_df, on='lead_id', how='left')
    merged = pd.merge(merged, campaigns_df, on='channel', how='left')
    return merged

def compute_kpis_global(merged_df: pd.DataFrame) -> dict:
    total_impressions = merged_df['impressions'].sum()
    total_clicks = merged_df['clicks'].sum()
    total_conversions = merged_df['conversions'].sum()
    total_cost = merged_df['cost'].sum()
    
    ctr = (total_clicks / total_impressions * 100) if total_impressions > 0 else 0
    conversion_rate = (total_conversions / total_clicks * 100) if total_clicks > 0 else 0
    cpl = (total_cost / total_conversions) if total_conversions > 0 else 0
    
    return {
        'CTR (%)': round(ctr, 2),
        'Taux de conversion (%)': round(conversion_rate, 2),
        'CPL (€)': round(cpl, 2),
        'Conversions totales': int(total_conversions),
        'Budget total (€)': round(total_cost, 2),
        'Impressions totales': int(total_impressions),
        'Clicks totaux': int(total_clicks)
    }

def compute_kpis_by_channel(merged_df: pd.DataFrame) -> pd.DataFrame:
    channel_stats = merged_df.groupby('channel').agg({
        'impressions': 'first',
        'clicks': 'first',
        'conversions': 'first',
        'cost': 'first',
        'lead_id': 'count'
    }).rename(columns={'lead_id': 'nb_leads'}).reset_index()
    
    channel_stats['CTR (%)'] = (channel_stats['clicks'] / channel_stats['impressions'] * 100).round(2)
    channel_stats['Taux_conversion (%)'] = (channel_stats['conversions'] / channel_stats['clicks'] * 100).round(2)
    channel_stats['CPL (€)'] = (channel_stats['cost'] / channel_stats['conversions']).round(2)
    
    channel_stats = channel_stats.fillna(0)
    channel_stats = channel_stats.replace([np.inf, -np.inf], 0)
    
    return channel_stats

def compute_campaign_table(campaigns_df: pd.DataFrame) -> pd.DataFrame:
    df = campaigns_df.copy()
    
    df['CTR (%)'] = (df['clicks'] / df['impressions'] * 100).round(2)
    df['Taux_conversion (%)'] = (df['conversions'] / df['clicks'] * 100).round(2)
    df['CPL (€)'] = (df['cost'] / df['conversions']).round(2)
    
    df = df.fillna(0)
    df = df.replace([np.inf, -np.inf], 0)
    
    return df

def compute_tables(merged_df: pd.DataFrame) -> dict:
    tables = {}
    
    for col in ['channel', 'status', 'region', 'device']:
        if col in merged_df.columns:
            counts = merged_df[col].value_counts()
            percentages = (counts / len(merged_df) * 100).round(2)
            tables[col] = pd.DataFrame({
                'Valeur': counts.index,
                'Nombre': counts.values,
                'Pourcentage (%)': percentages.values
            })
    
    return tables

def plot_bar_ctr_by_channel(channel_stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(channel_stats)))
    
    bars = ax.bar(channel_stats['channel'], channel_stats['CTR (%)'], color=colors, edgecolor='navy')
    
    ax.set_xlabel('Canal', fontsize=12, fontweight='bold')
    ax.set_ylabel('CTR (%)', fontsize=12, fontweight='bold')
    ax.set_title('CTR par Canal', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars, channel_stats['CTR (%)']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def plot_bar_conversion_by_channel(channel_stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(channel_stats)))
    
    bars = ax.bar(channel_stats['channel'], channel_stats['Taux_conversion (%)'], 
                  color=colors, edgecolor='darkgreen')
    
    ax.set_xlabel('Canal', fontsize=12, fontweight='bold')
    ax.set_ylabel('Taux de conversion (%)', fontsize=12, fontweight='bold')
    ax.set_title('Taux de Conversion par Canal', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars, channel_stats['Taux_conversion (%)']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def plot_bar_cpl_by_channel(channel_stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Oranges(np.linspace(0.4, 0.8, len(channel_stats)))
    
    bars = ax.bar(channel_stats['channel'], channel_stats['CPL (€)'], 
                  color=colors, edgecolor='darkorange')
    
    ax.set_xlabel('Canal', fontsize=12, fontweight='bold')
    ax.set_ylabel('CPL (€)', fontsize=12, fontweight='bold')
    ax.set_title('Coût Par Lead (CPL) par Canal', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars, channel_stats['CPL (€)']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{val:.1f}€', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def plot_stacked_bar_status_by_region(merged_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 7))
    
    cross_tab = pd.crosstab(merged_df['region'], merged_df['status'], normalize='index') * 100
    colors = plt.cm.Set2(np.linspace(0, 1, len(cross_tab.columns)))
    cross_tab.plot(kind='bar', stacked=True, ax=ax, color=colors, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Région', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pourcentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Répartition des Statuts par Région (%)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Statut', bbox_to_anchor=(1.02, 1), loc='upper left')
    
    plt.tight_layout()
    return fig

def plot_pie_device(merged_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    device_counts = merged_df['device'].value_counts()
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(device_counts)))
    
    wedges, texts, autotexts = ax.pie(
        device_counts.values, 
        labels=device_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=[0.02] * len(device_counts),
        shadow=True,
        startangle=90
    )
    
    ax.set_title('Répartition des Leads par Device', fontsize=14, fontweight='bold')
    
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    plt.tight_layout()
    return fig

def plot_bar_budget_by_channel(channel_stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Purples(np.linspace(0.4, 0.8, len(channel_stats)))
    
    bars = ax.bar(channel_stats['channel'], channel_stats['cost'], 
                  color=colors, edgecolor='purple')
    
    ax.set_xlabel('Canal', fontsize=12, fontweight='bold')
    ax.set_ylabel('Budget (€)', fontsize=12, fontweight='bold')
    ax.set_title('Budget Dépensé par Canal', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars, channel_stats['cost']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, 
                f'{val:,.0f}€', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def plot_bar_budget_vs_conversions(channel_stats: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    x = np.arange(len(channel_stats))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, channel_stats['cost'], width, 
                    label='Budget (€)', color='steelblue', edgecolor='navy')
    
    ax1.set_xlabel('Canal', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Budget (€)', fontsize=12, fontweight='bold', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, channel_stats['conversions'], width, 
                    label='Conversions', color='coral', edgecolor='darkred')
    
    ax2.set_ylabel('Conversions', fontsize=12, fontweight='bold', color='coral')
    ax2.tick_params(axis='y', labelcolor='coral')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(channel_stats['channel'], rotation=45, ha='right')
    ax1.set_title('Budget vs Conversions par Canal', fontsize=14, fontweight='bold')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    return fig

def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode('utf-8')

def create_kpi_summary(kpis_global: dict, kpis_channel: pd.DataFrame, 
                       campaign_table: pd.DataFrame) -> bytes:
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        global_df = pd.DataFrame([kpis_global])
        global_df.to_excel(writer, sheet_name='KPI_Globaux', index=False)
        kpis_channel.to_excel(writer, sheet_name='KPI_par_Canal', index=False)
        campaign_table.to_excel(writer, sheet_name='KPI_par_Campagne', index=False)
    
    return output.getvalue()

def main():
    st.title("SmartMarket Analytics")
    st.markdown("---")
    
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'leads_df' not in st.session_state:
        st.session_state.leads_df = None
    if 'campaigns_df' not in st.session_state:
        st.session_state.campaigns_df = None
    if 'crm_df' not in st.session_state:
        st.session_state.crm_df = None
    
    with st.sidebar:
        st.header("Chargement des donnees")
        
        leads_file = st.file_uploader(
            "Leads (CSV)", 
            type=['csv'],
            help="Colonnes requises: lead_id, date, channel, device"
        )
        
        campaigns_file = st.file_uploader(
            "Campaigns (JSON)", 
            type=['json'],
            help="Colonnes requises: campaign_id, channel, cost, impressions, clicks, conversions"
        )
        
        crm_file = st.file_uploader(
            "CRM (Excel)", 
            type=['xlsx'],
            help="Colonnes requises: lead_id, company_size, sector, region, status"
        )
        
        if leads_file and campaigns_file and crm_file:
            if st.button("Valider et charger", type="primary", use_container_width=True):
                with st.spinner("Chargement en cours..."):
                    leads_df = load_leads(leads_file)
                    campaigns_df = load_campaigns(campaigns_file)
                    crm_df = load_crm(crm_file)
                    
                    is_valid, errors = validate_all_schemas(leads_df, campaigns_df, crm_df)
                    
                    if errors:
                        for error in errors:
                            if error.startswith("[ERREUR]"):
                                st.error(error)
                            else:
                                st.warning(error)
                    
                    if is_valid:
                        st.session_state.leads_df = leads_df
                        st.session_state.campaigns_df = campaigns_df
                        st.session_state.crm_df = crm_df
                        st.session_state.data_loaded = True
                        st.success("Donnees chargees avec succes !")
                        st.rerun()
                    else:
                        st.error("Veuillez corriger les erreurs avant de continuer.")
    
    if not st.session_state.data_loaded:
        st.info("Veuillez charger les donnees via la sidebar.")
        
        with st.expander("Format des fichiers attendus"):
            st.markdown("""
            **leads_smartmarket.csv**
            - `lead_id`: Identifiant du lead
            - `date`: Date (format AAAA-MM-JJ)
            - `channel`: Canal d'acquisition
            - `device`: Type d'appareil
            
            **campaign_smartmarket.json**
            - `campaign_id`: Identifiant de la campagne
            - `channel`: Canal
            - `cost`: Coût de la campagne
            - `impressions`: Nombre d'impressions
            - `clicks`: Nombre de clics
            - `conversions`: Nombre de conversions
            
            **crm_smartmarket.xlsx**
            - `lead_id`: Identifiant du lead
            - `company_size`: Taille de l'entreprise
            - `sector`: Secteur d'activité
            - `region`: Région
            - `status`: Statut du lead
            """)
        return
    
    with st.sidebar:
        st.markdown("---")
        st.header("Filtres")
        
        leads_temp = st.session_state.leads_df.copy()
        leads_temp['date'] = pd.to_datetime(leads_temp['date'], errors='coerce')
        leads_temp['year_month'] = leads_temp['date'].dt.to_period('M').astype(str)
        
        available_months = sorted(leads_temp['year_month'].dropna().unique().tolist())
        
        filter_type = st.radio(
            "Type de filtre",
            ["Sélection par mois", "Plage de dates"],
            index=0
        )
        
        selected_months = None
        date_range = None
        
        if filter_type == "Sélection par mois":
            default_month = '2025-09' if '2025-09' in available_months else (available_months[0] if available_months else None)
            default_index = available_months.index(default_month) if default_month in available_months else 0
            
            selected_months = st.multiselect(
                "Sélectionnez le(s) mois",
                options=available_months,
                default=[available_months[default_index]] if available_months else []
            )
            
            if not selected_months:
                selected_months = available_months
        else:
            min_date = leads_temp['date'].min().date()
            max_date = leads_temp['date'].max().date()
            
            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input("Date début", value=min_date, min_value=min_date, max_value=max_date)
            with col2:
                end_date = st.date_input("Date fin", value=max_date, min_value=min_date, max_value=max_date)
            
            date_range = (start_date, end_date)
    
    leads_filtered = apply_filters(
        st.session_state.leads_df, 
        selected_months=selected_months,
        date_range=date_range
    )
    
    merged_df = merge_data(leads_filtered, st.session_state.crm_df, st.session_state.campaigns_df)
    
    kpis_global = compute_kpis_global(merged_df)
    kpis_channel = compute_kpis_by_channel(merged_df)
    campaign_table = compute_campaign_table(st.session_state.campaigns_df)
    tables = compute_tables(merged_df)
    
    tab1, tab2, tab3 = st.tabs(["Analyse", "Visualisations", "Dashboard"])
    
    with tab1:
        st.header("Analyse des Donnees")
        
        st.subheader("Apercu des donnees fusionnees")
        st.dataframe(merged_df.head(20), use_container_width=True)
        st.caption(f"Total: {len(merged_df)} lignes après filtrage")
        
        st.markdown("---")
        
        st.subheader("Statistiques descriptives")
        numeric_cols = ['cost', 'impressions', 'clicks', 'conversions']
        available_numeric = [col for col in numeric_cols if col in merged_df.columns]
        
        if available_numeric:
            st.dataframe(merged_df[available_numeric].describe().round(2), use_container_width=True)
        
        st.markdown("---")
        
        st.subheader("Repartitions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'channel' in tables:
                st.markdown("**Par Canal**")
                st.dataframe(tables['channel'], use_container_width=True, hide_index=True)
            
            if 'region' in tables:
                st.markdown("**Par Région**")
                st.dataframe(tables['region'], use_container_width=True, hide_index=True)
        
        with col2:
            if 'status' in tables:
                st.markdown("**Par Statut**")
                st.dataframe(tables['status'], use_container_width=True, hide_index=True)
            
            if 'device' in tables:
                st.markdown("**Par Device**")
                st.dataframe(tables['device'], use_container_width=True, hide_index=True)
    
    with tab2:
        st.header("Visualisations")
        
        st.subheader("Performance par Canal")
        
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_bar_ctr_by_channel(kpis_channel))
        with col2:
            st.pyplot(plot_bar_conversion_by_channel(kpis_channel))
        
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_bar_cpl_by_channel(kpis_channel))
        with col2:
            st.pyplot(plot_pie_device(merged_df))
        
        st.markdown("---")
        
        st.subheader("Segmentation")
        st.pyplot(plot_stacked_bar_status_by_region(merged_df))
        
        st.markdown("---")
        
        st.subheader("Budget & Campagnes")
        
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_bar_budget_by_channel(kpis_channel))
        with col2:
            st.pyplot(plot_bar_budget_vs_conversions(kpis_channel))
        
        st.subheader("Detail des Campagnes")
        
        campaign_display = campaign_table.sort_values(
            by=['CPL (€)', 'conversions'], 
            ascending=[True, False]
        )
        
        st.dataframe(
            campaign_display[['campaign_id', 'channel', 'cost', 'impressions', 'clicks', 
                            'conversions', 'CTR (%)', 'Taux_conversion (%)', 'CPL (€)']],
            use_container_width=True,
            hide_index=True
        )
    
    with tab3:
        st.header("Dashboard Direction")
        
        st.subheader("KPIs Globaux")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("CTR Global", f"{kpis_global['CTR (%)']:.2f}%")
        with col2:
            st.metric("Taux Conversion", f"{kpis_global['Taux de conversion (%)']:.2f}%")
        with col3:
            st.metric("CPL Global", f"{kpis_global['CPL (€)']:.2f}€")
        with col4:
            st.metric("Conversions", f"{kpis_global['Conversions totales']:,}")
        with col5:
            st.metric("Budget Total", f"{kpis_global['Budget total (€)']:,.2f}€")
        
        st.markdown("---")
        
        st.subheader("Performance par Canal")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.pyplot(plot_bar_ctr_by_channel(kpis_channel))
        with col2:
            st.pyplot(plot_bar_conversion_by_channel(kpis_channel))
        with col3:
            st.pyplot(plot_bar_cpl_by_channel(kpis_channel))
        
        st.markdown("---")
        
        st.subheader("Analyse Budget")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.pyplot(plot_bar_budget_by_channel(kpis_channel))
        with col2:
            st.markdown("**Campagnes (triees par CPL)**")
            campaign_sorted = campaign_table.sort_values(by='CPL (€)', ascending=True)
            st.dataframe(
                campaign_sorted[['campaign_id', 'channel', 'cost', 'conversions', 'CPL (€)']],
                use_container_width=True,
                hide_index=True
            )
        
        st.markdown("---")
        
        st.subheader("Segmentation Regionale")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.pyplot(plot_stacked_bar_status_by_region(merged_df))
        with col2:
            st.markdown("**Repartition par Statut**")
            if 'status' in tables:
                st.dataframe(tables['status'], use_container_width=True, hide_index=True)
    
    with st.sidebar:
        st.markdown("---")
        st.header("Exports")
        
        csv_merged = convert_df_to_csv(merged_df)
        st.download_button(
            label="Telecharger data_merged_filtered.csv",
            data=csv_merged,
            file_name="data_merged_filtered.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        kpi_summary = create_kpi_summary(kpis_global, kpis_channel, campaign_table)
        st.download_button(
            label="Telecharger kpi_summary.xlsx",
            data=kpi_summary,
            file_name="kpi_summary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
        
        st.markdown("---")
        st.caption("SmartMarket Analytics v1.0")

if __name__ == "__main__":
    main()
