#!/usr/bin/env python3
"""
Convert the reconciled PAPER_DRAFT_v6.md to PDF with embedded figures.
"""

import markdown
from weasyprint import HTML, CSS
from pathlib import Path
import re
import os

# Change to docs directory
os.chdir(Path(__file__).parent)

# Read the markdown file
md_path = Path("PAPER_DRAFT_v6.md")
with open(md_path, 'r', encoding='utf-8') as f:
    md_content = f.read()

# Fix image paths to be absolute paths for weasyprint
# Convert: ![Figure 1](figures/figure1...png)
# To absolute path
figures_dir = Path(__file__).parent / "figures"
md_content = re.sub(
    r'!\[(.*?)\]\(figures/',
    f'![\\1]({figures_dir}/',
    md_content
)

# Convert markdown to HTML
md = markdown.Markdown(extensions=['extra', 'tables', 'toc', 'fenced_code'])
html_content = md.convert(md_content)

# Create a styled HTML document
html_doc = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        @page {{
            size: letter;
            margin: 0.85in;
            @bottom-center {{
                content: counter(page);
                font-size: 10pt;
            }}
        }}
        body {{
            font-family: 'Times New Roman', Times, serif;
            font-size: 11pt;
            line-height: 1.6;
            color: #000;
        }}
        h1 {{
            font-size: 18pt;
            font-weight: bold;
            margin-top: 0;
            margin-bottom: 12pt;
            text-align: center;
            line-height: 1.3;
        }}
        h2 {{
            font-size: 14pt;
            font-weight: bold;
            margin-top: 20pt;
            margin-bottom: 10pt;
            border-bottom: 1px solid #ccc;
            padding-bottom: 4pt;
        }}
        h3 {{
            font-size: 12pt;
            font-weight: bold;
            margin-top: 16pt;
            margin-bottom: 8pt;
        }}
        h4 {{
            font-size: 11pt;
            font-weight: bold;
            margin-top: 14pt;
            margin-bottom: 6pt;
        }}
        p {{
            margin-bottom: 8pt;
            text-align: justify;
        }}
        img {{
            max-width: 100%;
            display: block;
            margin: 16pt auto;
        }}
        table {{
            border-collapse: collapse;
            margin: 14pt auto;
            width: 95%;
            font-size: 10pt;
        }}
        th, td {{
            border: 1px solid #999;
            padding: 6pt 8pt;
            text-align: left;
        }}
        th {{
            background-color: #f0f0f0;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #fafafa;
        }}
        code {{
            font-family: 'Courier New', monospace;
            font-size: 9pt;
            background-color: #f5f5f5;
            padding: 1pt 3pt;
            border-radius: 2pt;
        }}
        pre {{
            font-family: 'Courier New', monospace;
            font-size: 8.5pt;
            background-color: #f5f5f5;
            padding: 10pt;
            border: 1px solid #ddd;
            border-radius: 4pt;
            overflow-x: auto;
            white-space: pre-wrap;
            word-wrap: break-word;
        }}
        pre code {{
            background-color: transparent;
            padding: 0;
        }}
        strong {{
            font-weight: bold;
        }}
        em {{
            font-style: italic;
        }}
        a {{
            color: #0066cc;
            text-decoration: none;
        }}
        hr {{
            border: none;
            border-top: 2px solid #333;
            margin: 24pt 0;
        }}
        ul, ol {{
            margin-bottom: 8pt;
            padding-left: 24pt;
        }}
        li {{
            margin-bottom: 4pt;
        }}
        blockquote {{
            margin: 12pt 20pt;
            padding: 8pt 12pt;
            border-left: 3pt solid #ccc;
            background-color: #fafafa;
            font-style: italic;
        }}
        /* Title block styling */
        body > p:first-of-type {{
            text-align: center;
        }}
    </style>
</head>
<body>
{html_content}
</body>
</html>
"""

# Write HTML to PDF
output_path = Path(__file__).parent / "karman-2026-small-data-domain-adaptation-v6.pdf"
HTML(string=html_doc, base_url=str(Path(__file__).parent)).write_pdf(str(output_path))

print(f"PDF generated successfully: {output_path}")
print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
