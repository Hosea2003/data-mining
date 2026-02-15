from fpdf import FPDF

sections = [
    ("Régression Linéaire Simple", "visualizations/regression_lineaire_simple.png"),
    ("Régression Linéaire Multiple", "visualizations/regression_lineaire_multiple.png"),
    ("Régression Polynomiale", "visualizations/regression_polynomiale.png"),
    ("K-Means (k=4)", "visualizations/kmeans.png"),
    ("K-NN (k=4)", "visualizations/knn.png"),
    ("SVM (Support Vector Machine)", "visualizations/svm.png"),
]

pdf = FPDF(orientation="L", format="A4")
pdf.set_auto_page_break(auto=False)

for title, img_path in sections:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 24)
    pdf.cell(0, 15, title, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    img_w = 250
    x = (297 - img_w) / 2
    pdf.image(img_path, x=x, y=pdf.get_y(), w=img_w)

pdf.output("rapport_resultats.pdf")
print("PDF généré : rapport_resultats.pdf")
