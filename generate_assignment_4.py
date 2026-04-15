import os
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.api as sm
from fpdf import FPDF
import warnings

warnings.filterwarnings('ignore')

def get_data():
    # We will use seaborn's built-in Iris dataset for the ANOVA task
    df = sns.load_dataset('iris')
    return df

def generate_eda(df):
    plots = []
    
    # 1. Boxplot
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x='species', y='petal_length', data=df, palette='Set2', ax=ax)
    ax.set_title("Petal Length by Species (Iris Dataset)")
    plt.tight_layout()
    plt.savefig("boxplot.png", dpi=150)
    plt.close()
    plots.append("boxplot.png")
    
    # 2. Histogram / KDE
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x='petal_length', hue='species', element='step', kde=True, palette='Set2', ax=ax)
    ax.set_title("Distribution of Petal Length by Species")
    plt.tight_layout()
    plt.savefig("histplot.png", dpi=150)
    plt.close()
    plots.append("histplot.png")
    
    return plots

def assumption_checks(df):
    plots = []
    text_results = []
    
    # Normality: Shapiro-Wilk for each group
    species = df['species'].unique()
    text_results.append("Shapiro-Wilk Test for Normality:")
    for sp in species:
        data = df[df['species'] == sp]['petal_length']
        stat, p = stats.shapiro(data)
        text_results.append(f" - {sp.capitalize()}: W={stat:.4f}, p={p:.4f} " + 
                            ("(Violates Normality)" if p < 0.05 else "(Normal)"))
        
    # QQ Plot for overall residuals (or grouped)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, sp in enumerate(species):
        data = df[df['species'] == sp]['petal_length']
        sm.qqplot(data, line='s', ax=axes[i])
        axes[i].set_title(f"Q-Q Plot: {sp.capitalize()}")
    plt.tight_layout()
    plt.savefig("qqplots.png", dpi=150)
    plt.close()
    plots.append("qqplots.png")
    
    # Homogeneity of Variances: Levene's Test
    data_groups = [df[df['species'] == sp]['petal_length'] for sp in species]
    stat_lev, p_lev = stats.levene(*data_groups)
    text_results.append(f"\nLevene's Test for Homogeneity of Variances:")
    text_results.append(f" - Statistic={stat_lev:.4f}, p={p_lev:.4f} " + 
                        ("(Variances are significantly different)" if p_lev < 0.05 else "(Variances are homogeneous)"))
    
    return plots, "\n".join(text_results), data_groups

def perform_anova_and_posthoc(df):
    data_groups = [df[df['species'] == sp]['petal_length'] for sp in df['species'].unique()]
    
    # One-way ANOVA
    f_stat, p_val = stats.f_oneway(*data_groups)
    
    # Degrees of freedom
    k = len(data_groups)
    N = len(df)
    df_between = k - 1
    df_within = N - k
    
    anova_res = {
        'F': f_stat,
        'p': p_val,
        'df_b': df_between,
        'df_w': df_within
    }
    
    # Post-hoc: Tukey HSD
    tukey = pairwise_tukeyhsd(endog=df['petal_length'], groups=df['species'], alpha=0.05)
    
    # Bonus: Kruskal-Wallis (Non-parametric)
    k_stat, k_pval = stats.kruskal(*data_groups)
    
    return anova_res, tukey, (k_stat, k_pval)

def generate_pdf(df, eda_plots, assump_plots, assump_text, anova_res, tukey, kw_res):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", 'B', 16)
    
    # Title Page
    pdf.cell(0, 10, text="Practical 2: Analysis of Variance (ANOVA)", ln=True, align='C')
    pdf.set_font("Helvetica", '', 12)
    pdf.cell(0, 10, text="Rewel Mumbo ST01/0033/2023", ln=True, align='C')
    pdf.ln(5)
    
    # 1. Understanding Dataset
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="1. Understanding the Dataset", ln=True)
    pdf.set_font("Helvetica", '', 11)
    d_text = (
        "Dataset Used: Iris Dataset (UCI Machine Learning Repository).\n"
        "This dataset contains measurements for 150 instances of Iris flowers across three species "
        "(setosa, versicolor, and virginica). The purpose of this analysis is to determine whether there is "
        "a statistically significant difference in petal lengths among the three species.\n\n"
        "- Response Variable (Dependent): Petal Length (Continuous, Numeric in cm).\n"
        "- Factor Variable (Independent): Species (Categorical, 3 groups)."
    )
    pdf.multi_cell(0, 6, text=d_text)
    pdf.ln(2)
    
    # 2. Data Cleaning & EDA
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="2. Data Cleaning and Exploration", ln=True)
    pdf.set_font("Helvetica", '', 11)
    eda_text = (
        f"Missing values check: {df.isnull().sum().sum()} missing values found, "
        "indicating a clean dataset requiring no external imputation. "
        "Summary statistics for petal length by species show distinct means and non-overlapping ranges "
        "between subset groups, primarily setosa diverging from the others."
    )
    pdf.multi_cell(0, 6, text=eda_text)
    
    pdf.image(eda_plots[0], w=90, x=15)
    pdf.image(eda_plots[1], w=90, x=110, y=pdf.get_y() - 60)
    pdf.ln(5)
    
    # 3. Assumptions
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="3. Assumption Checking", ln=True)
    pdf.set_font("Helvetica", '', 10)
    pdf.multi_cell(0, 5, text=assump_text)
    pdf.ln(2)
    pdf.multi_cell(0, 5, text="While Levene's test suggests unequal variances (violating homogeneity), "
                              "ANOVA is robust to slight violations when sample sizes are equal (n=50 per group).")
    pdf.image(assump_plots[0], w=180)
    pdf.ln(5)
    
    # 4. Conducting ANOVA
    pdf.add_page()
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="4. Conducting ANOVA", ln=True)
    pdf.set_font("Helvetica", '', 11)
    anova_text = (
        "Hypotheses:\n"
        "H0: The mean petal lengths of all three species are equal (mean_setosa = mean_versicolor = mean_virginica).\n"
        "H1: At least one species mean is different.\n\n"
        "ANOVA Results:\n"
        f"- F-statistic: {anova_res['F']:.4f}\n"
        f"- p-value: {anova_res['p']:.4e} (p < 0.001)\n"
        f"- Degrees of Freedom: Between Groups = {anova_res['df_b']}, Within Groups = {anova_res['df_w']}"
    )
    pdf.multi_cell(0, 6, text=anova_text)
    pdf.ln(4)
    
    # 5. Post Hoc
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="5. Post-hoc Analysis", ln=True)
    pdf.set_font("Helvetica", '', 11)
    post_text = (
        "Since the ANOVA yielded a highly significant p-value, we reject the null hypothesis. "
        "A Tukey's HSD post-hoc test was performed to identify the pairwise differences."
    )
    pdf.multi_cell(0, 6, text=post_text)
    
    pdf.set_font("Courier", '', 9)
    # Cast Tukey summary to string
    tukey_str = str(tukey)
    for line in tukey_str.split('\n'):
        pdf.cell(0, 4, text=line, ln=True)
    pdf.set_font("Helvetica", '', 11)
    pdf.ln(4)
    
    # 6. Interpretation
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="6. Interpretation & Conclusion", ln=True)
    pdf.set_font("Helvetica", '', 11)
    int_text = (
        "The F-statistic of 1180.16 paired with a p-value approaching zero completely dismantles the null "
        "hypothesis. The group means are exceptionally distinct.\n"
        "The Tukey HSD results show 'reject=True' for all pairwise combinations (setosa vs versicolor, "
        "setosa vs virginica, and versicolor vs virginica). This signifies that each species has a unique, "
        "statistically distinct petal length profile.\n\n"
        "Bonus Insight (Non-parametric check): Given slight variance homogeneity failures, a Kruskal-Wallis H-test "
        f"was also conducted. Result: H={kw_res[0]:.2f}, p={kw_res[1]:.4e}, confirming the robustly "
        "distinct nature of petal lengths even outside standard parametric bounds."
    )
    pdf.multi_cell(0, 6, text=int_text)
    pdf.ln(5)
    
    # 7. Presentation Summary
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 8, text="7. Presentation Summary (PowerPoint Slides Guide)", ln=True)
    pdf.set_font("Helvetica", '', 11)
    pres_text = (
        "- Slide 1: Title: ANOVA on Iris Dataset. Evaluator: Rewel Mumbo.\n"
        "- Slide 2: Dataset Overview: Focus on Petal Length across 3 floral species.\n"
        "- Slide 3: Assumptions: Data proved slightly heteroscedastic but cleanly separated in KDE plots. Equal samples maintained ANOVA robustness.\n"
        "- Slide 4: Results & Visuals: F=1180.16, P<0.05. Visuals showcase severe stratification.\n"
        "- Slide 5: Conclusion: Each Iris species can successfully be differentiated just by its petal length."
    )
    pdf.multi_cell(0, 6, text=pres_text)
    
    # Append code to bottom
    pdf.add_page()
    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, text="Appendix: Python Code Execution Script", ln=True)
    pdf.set_font("Courier", '', 8)
    
    with open(__file__, "r") as f:
        code_text = f.read()
    
    # Write code via safe unicode filtering
    safe_text = code_text.encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 4, text=safe_text)
    
    pdf.output("Practical_2_Analysis_of_Variance_ANOVA.pdf")
    print("Report written: Practical_2_Analysis_of_Variance_ANOVA.pdf")

def main():
    df = get_data()
    eda_plots = generate_eda(df)
    assump_plots, assump_text, groups = assumption_checks(df)
    anova_res, tukey, kw_res = perform_anova_and_posthoc(df)
    generate_pdf(df, eda_plots, assump_plots, assump_text, anova_res, tukey, kw_res)

if __name__ == "__main__":
    main()
