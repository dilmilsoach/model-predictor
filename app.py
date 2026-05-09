import numpy as np
from flask import Flask, render_template, request
import plotly.graph_objects as go
import plotly.io as pio
from scipy import stats

app = Flask(__name__)

def get_best_fit(data):
    # Candidate distributions the computer will test
    dist_names = ['norm', 'uniform', 'expon', 'lognorm']
    results = []

    for name in dist_names:
        dist = getattr(stats, name)
        # MLE: Maximum Likelihood Estimation to find best parameters
        params = dist.fit(data)
        
        # K-S Test: D is distance, p is probability of fit
        D, p = stats.kstest(data, name, args=params)
        results.append({'name': name, 'p': p, 'params': params})

    # The winner has the highest p-value
    best = max(results, key=lambda x: x['p'])
    return best, results

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            true_dist = request.form.get('true_dist')
            n = int(request.form.get('sample_size', 100))
            
            # Step 1: Generate Data (The "Ground Truth")
            if true_dist == 'norm': data = np.random.normal(50, 10, n)
            elif true_dist == 'uniform': data = np.random.uniform(20, 80, n)
            elif true_dist == 'expon': data = np.random.exponential(30, n)
            elif true_dist == 'lognorm': data = np.random.lognormal(3, 0.3, n)
            else: data = np.random.normal(0, 1, n)

            # Step 2: Computer Analysis
            best_fit, all_results = get_best_fit(data)

            # Step 3: Visualization with Ground Truth in Title
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=data, nbinsx=30, name="Observed Data", 
                marker_color='#636EFA', opacity=0.6
            ))
            
            # Generate the PDF curve for the "Best Fit" guess
            x_range = np.linspace(min(data), max(data), 100)
            fitted_dist = getattr(stats, best_fit['name'])
            pdf = fitted_dist.pdf(x_range, *best_fit['params'])
            
            # Scale PDF to match histogram area
            pdf_scaled = pdf * (len(data) * (max(data) - min(data)) / 30)
            
            fig.add_trace(go.Scatter(
                x=x_range, y=pdf_scaled, mode='lines', 
                name=f"Fitted {best_fit['name']}", 
                line=dict(color='red', width=3)
            ))

            fig.update_layout(
                title=f"Data Generated from: <b>{true_dist.upper()}</b>",
                template="plotly_white", 
                margin=dict(t=80, l=20, r=20, b=20), 
                height=450
            )
            
            prediction = {
                'true_dist': true_dist,
                'guess': best_fit['name'],
                'p_value': round(best_fit['p'], 4),
                'success': (true_dist == best_fit['name']),
                'plot': pio.to_html(fig, full_html=False),
                'all_scores': all_results
            }
        except Exception as e:
            print(f"Deployment Error: {e}")

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)