"""Draw selective accuracy against coverage from threshold sweeps."""
from pathlib import Path


def render(curve):
    def point(item):
        return 76 + 710*item["coverage"], 310 - 250*(item["accuracy"]-.6)/.4

    chart = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 380" role="img" aria-labelledby="title desc">
<title id="title">V4 accuracy among claims above the confidence threshold</title>
<desc id="desc">On 300 development claims, a threshold of 0.80 covers 30.3 percent with 92.3 percent accuracy. At 0.70, coverage rises to 49.7 percent and accuracy falls to 83.9 percent.</desc>
<rect width="840" height="380" rx="12" fill="#faf9f2"/>
<g font-family="Arial, sans-serif" fill="#153e33" font-size="15">
<text x="28" y="30" font-weight="bold" font-size="18">Accuracy on unflagged claims</text>
<text x="786" y="30" text-anchor="end">SciFact dev · 300 claims</text>''']
    for i in range(5):
        y = 60 + 62.5*i
        chart.append(f'<path d="M76 {y}H786" stroke="#d9ded6"/><text x="64" y="{y+5}" text-anchor="end">{100-i*10}%</text>')
    for i in range(6):
        chart.append(f'<text x="{76+142*i}" y="335" text-anchor="middle">{20*i}%</text>')
    points = " ".join("%.2f,%.2f" % point(item) for item in curve if item["accuracy"] is not None)
    chart.append(f'<polyline points="{points}" fill="none" stroke="#1d6c51" stroke-width="3" stroke-linejoin="round"/>')
    for t in [90, 80, 70, 60, 50]:
        x, y = point(curve[t])
        color = "#a33d1d" if t == 80 else "#153e33"
        if t == 80:
            chart.append(f'<path d="M{x} {y}V310" stroke="{color}" stroke-dasharray="4 5"/>')
        chart.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="2"/>')
        label = "0.80 default" if t == 80 else f"{t/100:.2f}"
        chart.append(f'<text x="{x+11}" y="{y-10}" font-weight="bold" fill="{color}">{label}</text>')
    chart.append('<text x="431" y="365" text-anchor="middle">Coverage · share of claims without a review flag</text></g></svg>')
    return "\n".join(chart) + "\n"


if __name__ == "__main__":
    import json
    report = json.loads(Path("reports/v4-review.json").read_text())
    Path("web/coverage.svg").write_text(render(report["curve"]))
