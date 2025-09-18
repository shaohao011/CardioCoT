import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from matplotlib.ticker import FormatStrFormatter

def plot_kaplan_meier(risk, time, indicator, log_dir):
    print("[!] plot kaplan meier curve...")
    indicator = indicator.astype(np.int64)
    import pandas as pd
    df = pd.DataFrame({
        'Survival_Time': time,
        'Event': indicator,
        'Risk_Score': risk
    })

    median_risk = np.median(df['Risk_Score'])
    print("median of risks: ", median_risk)
    df['Risk_Group'] = ['Low' if score < median_risk else 'High' for score in df['Risk_Score']]

    kmf = KaplanMeierFitter()

    censor_style = {
        'marker': '|',  
        'ms': 6,       
        'mew': 1       
    }
    high_risk = df[df['Risk_Group'] == 'High']
    kmf.fit(high_risk['Survival_Time'], event_observed=high_risk['Event'])
    kmf.plot(label='High Risk', ci_show=False, color='#FF001F', show_censors=True,censor_styles=censor_style)

    low_risk = df[df['Risk_Group'] == 'Low']
    try:
        kmf.fit(low_risk['Survival_Time'], event_observed=low_risk['Event'])
    except:
        print(df['Risk_Score'])
        print(low_risk)
        print("error")
        assert False

    kmf.plot(label='Low Risk', ci_show=False, color="#00B7FF", show_censors=True,censor_styles=censor_style)

    results = logrank_test(high_risk['Survival_Time'], low_risk['Survival_Time'], event_observed_A=high_risk['Event'], event_observed_B=low_risk['Event'])
    p_value = results.p_value

    plt.xlabel('Time (months)')
    plt.ylabel('Survival Probability')

    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    bottom,top = plt.ylim()
    plt.ylim(bottom-0.065, top)

    plt.legend(loc='upper right', fontsize=10)

    plt.text(x=0.15,y=0.15, s=f'P-value = {p_value:.2e}', transform=plt.gcf().transFigure, fontsize=10)

    plt.savefig(f"{log_dir}/Kaplan-Meier_plot.png", bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    risk = np.array([0.2, 0.8, 0.5, 0.9, 0.3, 0.7, 0.6, 0.4, 0.1, 0.9])
    time = np.array([5, 6, 6, 2, 4, 7, 8, 3, 9, 10])
    indicator = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 0])

    plot_kaplan_meier(risk, time, indicator, "./")