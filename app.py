import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from flask import Flask, render_template, request
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Create folders automatically
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/results", exist_ok=True)
os.makedirs("static/graphs", exist_ok=True)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
GRAPH_FOLDER = "static/graphs"

model = YOLO("best.pt")  # your trained tooth numbering model

def analyze_tooth_darkness(tooth_crop):
    gray = cv2.cvtColor(tooth_crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)

    dark_pixels = cv2.countNonZero(mask)
    total_pixels = tooth_crop.shape[0] * tooth_crop.shape[1]

    ratio = dark_pixels / total_pixels
    return ratio, mask

def create_stock_market_graph(tooth_data):
    """Create a stock market style line graph for cavity severity"""
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    # Prepare data
    teeth_labels = [data['label'] for data in tooth_data]
    ratios = [data['ratio'] for data in tooth_data]
    x_positions = range(len(teeth_labels))
    
    # Create main line with gradient fill
    ax.plot(x_positions, ratios, color='#00f3ff', linewidth=3, marker='o', 
            markersize=8, markerfacecolor='white', markeredgecolor='#00f3ff', 
            label='Cavity Severity', zorder=5)
    
    # Fill area under the line with gradient based on threshold
    ax.fill_between(x_positions, 0, ratios, where=[r <= 0.08 for r in ratios],
                    color='#39ff14', alpha=0.3, label='Safe Zone (<8%)', interpolate=True)
    ax.fill_between(x_positions, 0, ratios, where=[r > 0.08 for r in ratios],
                    color='#ff073a', alpha=0.3, label='Risk Zone (>8%)', interpolate=True)
    
    # Add threshold line
    ax.axhline(y=0.08, color='#ffd700', linestyle='--', linewidth=2, 
               label='Cavity Threshold (8%)', alpha=0.8)
    
    # Add candlestick-like markers for each point
    for i, (x, ratio) in enumerate(zip(x_positions, ratios)):
        if ratio > 0.08:
            # Red candle for cavity
            ax.add_patch(plt.Rectangle((x-0.2, 0), 0.4, ratio, 
                                       facecolor='#ff073a', alpha=0.2, edgecolor='#ff073a', linewidth=1))
            # Add up arrow for high severity
            ax.annotate('↑', xy=(x, ratio), xytext=(x, ratio+0.01), 
                       ha='center', color='#ff073a', fontsize=12, fontweight='bold')
        else:
            # Green candle for healthy
            ax.add_patch(plt.Rectangle((x-0.2, 0), 0.4, ratio, 
                                       facecolor='#39ff14', alpha=0.2, edgecolor='#39ff14', linewidth=1))
    
    # Customize the chart to look like stock market
    ax.set_xticks(x_positions)
    ax.set_xticklabels(teeth_labels, rotation=45, ha='right', fontsize=10, color='white')
    ax.set_ylim(0, max(ratios) * 1.2 if ratios else 0.5)
    ax.set_ylabel('Cavity Severity Ratio (Dark Pixels %)', color='white', fontsize=12)
    ax.set_xlabel('Tooth Number', color='white', fontsize=12)
    ax.set_title('📈 CAVITY SEVERITY GRAPH', 
                color='white', fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.2, linestyle='--', color='white')
    
    # Customize spines
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add legend
    ax.legend(loc='upper left', framealpha=0.7, facecolor='#1a1a2e', edgecolor='white')
    
    # Add volume bars (like stock volume)
    ax2 = ax.twinx()
    volume_bars = [1 if r > 0.08 else 0.5 for r in ratios]
    colors_volume = ['#ff073a' if r > 0.08 else '#39ff14' for r in ratios]
    ax2.bar(x_positions, volume_bars, width=0.3, alpha=0.3, color=colors_volume)
    ax2.set_ylim(0, 2)
    ax2.set_ylabel('Risk Volume', color='white', fontsize=10)
    ax2.tick_params(colors='white')
    ax2.spines['right'].set_color('white')
    ax2.spines['top'].set_visible(False)
    
    plt.tight_layout()
    
    # Save the graph
    chart_path = os.path.join(GRAPH_FOLDER, 'stock_market_graph.png')
    plt.savefig(chart_path, dpi=100, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    
    return 'stock_market_graph.png'

def create_advanced_visualizations(report_data, cavity_teeth, all_teeth, tooth_data):
    """Create multiple visualization graphs"""
    
    # Set modern style
    plt.style.use('dark_background')
    
    # 1. Cavity Distribution Bar Chart
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig1.patch.set_facecolor('#1a1a2e')
    
    # Bar chart
    colors = ['#ff4d4d' if tooth in cavity_teeth else '#4caf50' for tooth in all_teeth]
    bars = ax1.bar(range(len(all_teeth)), [1]*len(all_teeth), color=colors, alpha=0.8)
    ax1.set_xticks(range(len(all_teeth)))
    ax1.set_xticklabels(all_teeth, rotation=45, fontsize=10, color='white')
    ax1.set_title('Tooth Cavity Status', color='white', fontsize=14, pad=20)
    ax1.set_ylabel('Status', color='white')
    ax1.set_ylim(0, 1.5)
    ax1.tick_params(colors='white')
    ax1.spines['bottom'].set_color('white')
    ax1.spines['left'].set_color('white')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#ff4d4d', label='Cavity Detected'),
                      Patch(facecolor='#4caf50', label='Healthy')]
    ax1.legend(handles=legend_elements, loc='upper right', facecolor='#1a1a2e')
    
    # 2. Pie Chart
    cavity_count = len(cavity_teeth)
    healthy_count = len(all_teeth) - cavity_count
    
    colors_pie = ['#ff4d4d', '#4caf50']
    wedges, texts, autotexts = ax2.pie([cavity_count, healthy_count], 
                                        labels=['Cavities', 'Healthy'],
                                        colors=colors_pie,
                                        autopct='%1.1f%%',
                                        startangle=90,
                                        textprops={'color': 'white'})
    ax2.set_title('Overall Cavity Distribution', color='white', fontsize=14, pad=20)
    
    plt.tight_layout()
    
    # Save bar/pie chart
    chart1_path = os.path.join(GRAPH_FOLDER, 'distribution_chart.png')
    plt.savefig(chart1_path, dpi=100, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    
    # 3. Severity Gauge Chart
    fig2 = plt.figure(figsize=(6, 4))
    fig2.patch.set_facecolor('#1a1a2e')
    
    severity_score = (cavity_count / len(all_teeth)) * 100 if all_teeth else 0
    
    # Create gauge
    ax = fig2.add_subplot(111, projection='polar')
    ax.set_theta_offset(np.pi/2)
    ax.set_theta_direction(-1)
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    
    # Color gradient
    theta = np.linspace(0, np.pi, 100)
    radii = [0.8] * 100
    colors_gauge = plt.cm.RdYlGn_r(theta / np.pi)
    
    ax.bar(theta, radii, width=theta[1]-theta[0], bottom=0.2,
           color=colors_gauge, alpha=0.7)
    
    # Needle
    needle_angle = (severity_score / 100) * np.pi
    ax.plot([needle_angle, needle_angle], [0.2, 0.9], 'w-', linewidth=3)
    ax.plot(needle_angle, 0.95, 'wo', markersize=10)
    
    # Remove axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines.clear()
    
    # Add title and score
    ax.text(0, 0, f'Cavity Severity: {severity_score:.1f}%', 
            ha='center', va='center', transform=ax.transAxes,
            color='white', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save gauge chart
    chart2_path = os.path.join(GRAPH_FOLDER, 'gauge_chart.png')
    plt.savefig(chart2_path, dpi=100, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    
    # 4. Create a modern dashboard-style visualization
    fig3 = plt.figure(figsize=(12, 4))
    fig3.patch.set_facecolor('#1a1a2e')
    
    # Tooth health matrix (grid)
    matrix_size = int(np.ceil(np.sqrt(len(all_teeth))))
    ax_matrix = fig3.add_subplot(131)
    ax_matrix.set_title('Tooth Health Matrix', color='white', fontsize=12)
    
    for i, tooth in enumerate(all_teeth):
        row = i // matrix_size
        col = i % matrix_size
        color = '#ff4d4d' if tooth in cavity_teeth else '#4caf50'
        circle = plt.Circle((col, -row), 0.4, color=color, alpha=0.8)
        ax_matrix.add_patch(circle)
        ax_matrix.text(col, -row, tooth.split('-')[-1], 
                      ha='center', va='center', color='white', fontsize=8)
    
    ax_matrix.set_xlim(-0.5, matrix_size-0.5)
    ax_matrix.set_ylim(-matrix_size+0.5, 0.5)
    ax_matrix.set_aspect('equal')
    ax_matrix.axis('off')
    
    # Statistics box
    ax_stats = fig3.add_subplot(132)
    ax_stats.axis('off')
    ax_stats.set_facecolor('#16213e')
    
    stats_text = f"""
    📊 DENTAL ANALYSIS SUMMARY
    
    Total Teeth: {len(all_teeth)}
    Healthy: {healthy_count}
    Cavities: {cavity_count}
    Detection Rate: {(cavity_count/len(all_teeth)*100):.1f}%
    
    Affected Teeth:
    {', '.join(cavity_teeth) if cavity_teeth else 'None'}
    """
    
    ax_stats.text(0.1, 0.5, stats_text, transform=ax_stats.transAxes,
                 fontsize=10, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='#0f3460', alpha=0.8),
                 color='white')
    
    # Progress bar
    ax_progress = fig3.add_subplot(133)
    ax_progress.set_title('Detection Progress', color='white', fontsize=12)
    
    categories = ['Analyzed', 'Remaining']
    values = [len(all_teeth), 0]
    colors_progress = ['#4caf50', '#808080']
    
    y_pos = np.arange(len(categories))
    bars = ax_progress.barh(y_pos, values, color=colors_progress)
    ax_progress.set_yticks(y_pos)
    ax_progress.set_yticklabels(categories, color='white')
    ax_progress.set_xlim(0, max(values)+1)
    ax_progress.set_xlabel('Count', color='white')
    ax_progress.tick_params(colors='white')
    ax_progress.spines['bottom'].set_color('white')
    ax_progress.spines['left'].set_color('white')
    ax_progress.spines['top'].set_visible(False)
    ax_progress.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save dashboard
    chart3_path = os.path.join(GRAPH_FOLDER, 'dashboard.png')
    plt.savefig(chart3_path, dpi=100, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    
    return ['distribution_chart.png', 'gauge_chart.png', 'dashboard.png']

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filename = secure_filename(file.filename)

            upload_path = os.path.join(UPLOAD_FOLDER, filename)
            result_path = os.path.join(RESULT_FOLDER, filename)

            file.save(upload_path)

            # Run YOLO detection
            results = model(upload_path, conf=0.25)

            image = cv2.imread(upload_path)

            report = []
            cavity_teeth = []
            all_teeth = []
            tooth_data = []  # Store detailed data for each tooth

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    label = model.names[cls]
                    all_teeth.append(label)

                    tooth_crop = image[y1:y2, x1:x2]
                    ratio, mask = analyze_tooth_darkness(tooth_crop)

                    # Store tooth data for visualizations
                    tooth_data.append({
                        'label': label,
                        'ratio': ratio,
                        'has_cavity': ratio > 0.08
                    })

                    if ratio > 0.08:
                        cavity_teeth.append(label)
                        report.append(
                            f"Tooth {label}: ⚠️ Possible cavity detected (Dark ratio: {ratio:.2f})"
                        )

                        heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
                        overlay = cv2.addWeighted(tooth_crop, 0.6, heatmap, 0.4, 0)

                        image[y1:y2, x1:x2] = overlay

                        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 69, 0), 3)  # Orange-Red
                        cv2.putText(image, f"{label} - Cavity",
                                    (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (255, 69, 0), 2)
                        
                        # Add glow effect
                        cv2.rectangle(image, (x1-1, y1-1), (x2+1, y2+1), (255, 100, 0), 1)
                    else:
                        report.append(f"Tooth {label}: ✅ No cavity detected")

                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 100), 2)  # Neon Green
                        cv2.putText(image, label,
                                    (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 100), 2)

            # Add futuristic overlay to the image
            h, w = image.shape[:2]
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 40), -1)
            image = cv2.addWeighted(overlay, 0.3, image, 0.7, 0)

            cv2.imwrite(result_path, image)

            # Create visualizations
            chart_files = create_advanced_visualizations(report, cavity_teeth, all_teeth, tooth_data)
            
            # Create stock market style graph
            stock_graph = create_stock_market_graph(tooth_data)

            # Calculate statistics
            cavity_count = len(cavity_teeth)
            healthy_count = len(all_teeth) - cavity_count
            severity_score = (cavity_count / len(all_teeth)) * 100 if all_teeth else 0

            # Prepare report with HTML formatting
            summary = f"""
            <div class="stats-grid">
                <div class="stat-card total-teeth">
                    <div class="stat-icon">🦷</div>
                    <div class="stat-value">{len(all_teeth)}</div>
                    <div class="stat-label">Total Teeth</div>
                </div>
                <div class="stat-card healthy-teeth">
                    <div class="stat-icon">✅</div>
                    <div class="stat-value">{healthy_count}</div>
                    <div class="stat-label">Healthy</div>
                </div>
                <div class="stat-card cavity-teeth">
                    <div class="stat-icon">⚠️</div>
                    <div class="stat-value">{cavity_count}</div>
                    <div class="stat-label">Cavities</div>
                </div>
                <div class="stat-card severity">
                    <div class="stat-icon">📊</div>
                    <div class="stat-value">{severity_score:.1f}%</div>
                    <div class="stat-label">Severity</div>
                </div>
            </div>

            <div class="affected-teeth">
                <h4>🔴 Affected Teeth</h4>
                <p>{', '.join(cavity_teeth) if cavity_teeth else 'No cavities detected'}</p>
            </div>

            <div class="detailed-report">
                <h4>📋 Detailed Analysis</h4>
                <div class="report-items">
                    {"".join([f'<div class="report-item {"cavity" if "⚠️" in item else "healthy"}">{item}</div>' for item in report])}
                </div>
            </div>
            """

            return render_template(
                "index.html",
                uploaded_image="uploads/" + filename,
                result_image="results/" + filename,
                distribution_chart="graphs/" + chart_files[0],
                gauge_chart="graphs/" + chart_files[1],
                dashboard_chart="graphs/" + chart_files[2],
                stock_graph="graphs/" + stock_graph,
                result_text=summary
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)