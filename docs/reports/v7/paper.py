"""Render this report's limited Markdown vocabulary to standalone XeLaTeX."""
from pathlib import Path
import re

DOCS = Path(__file__).resolve().parents[2]
base = DOCS/'PEN_SPIN_REPORT'
head = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=23mm,top=22mm,bottom=22mm,headheight=15pt]{geometry}
\usepackage{fontspec,graphicx,booktabs,xcolor,fancyhdr,tabularx}
\setmainfont[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]{texgyrepagella}
\setsansfont[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]{texgyreheros}
\setmonofont[Scale=.88]{lmmono10-regular.otf}
\definecolor{navy}{HTML}{172E45}
\definecolor{sea}{HTML}{006F64}
\usepackage[colorlinks=true,urlcolor=sea,linkcolor=sea]{hyperref}
\hypersetup{pdftitle={Expert traces, controller selection and the cost of losing the pen}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\sffamily\bfseries\small\color{sea}LaRes\quad /\quad EMPIRICAL REPORT}
\fancyhead[R]{\sffamily\small\color{navy}Robot control\quad /\quad Pen spinning}
\fancyfoot[L]{\sffamily\small\color{navy}LaRes\quad /\quad December 2026}
\fancyfoot[R]{\sffamily\color{navy}\thepage}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6.5pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.28}
\linespread{1.065}
\raggedbottom
\begin{document}
\color{navy}
"""
def plain(text):
    return re.sub(r'[%&#_$]',lambda m:'\\'+m[0],text).replace('−',r'\ensuremath{-}').replace('→',r'\ensuremath{\rightarrow}').replace('≥',r'\ensuremath{\geq}').replace('±',r'\ensuremath{\pm}')


def inline(text):
    pattern = r'\[([^]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|\x60([^\x60]+)\x60|\*([^*]+)\*'
    out, i = '', 0
    for m in re.finditer(pattern, text):
        out += plain(text[i:m.start()])
        label,url,bold,mono,em = m.groups()
        if url:
            if not url.startswith('https://'):
                target = (DOCS/url).resolve()
                kind = 'tree' if target.is_dir() else 'blob'
                url = f'https://github.com/romycyy/LaRes/{kind}/staging/'+str(target.relative_to(DOCS.parent))
            out += r'\href{'+url+'}{'+plain(label)+'}'
        elif bold:
            out += r'\textbf{'+inline(bold)+'}'
        elif mono:
            out += r'\texttt{'+plain(mono)+'}'
        else:
            out += r'\emph{'+plain(em)+'}'
        i=m.end()
    return out + plain(text[i:])


def render():
    lines = base.with_suffix('.md').read_text().splitlines()
    out = [head]
    while lines:
        line = lines.pop(0)
        if not line:
            continue
        if line == '<!-- page -->':
            out.append(r'\newpage')
        elif line.startswith('# '):
            out.append(r'{\sffamily\bfseries\fontsize{25}{29}\selectfont '+inline(line[2:])+r'\par}')
        elif line.startswith('## '):
            out.append(r'\vspace{2mm}{\sffamily\bfseries\fontsize{16}{19}\selectfont\color{sea} '+inline(line[3:])+r'\par}\nopagebreak')
        elif line.startswith('!['):
            path = line.split('](')[1][:-1]
            out.append(r'\par\centerline{\includegraphics[width=.97\linewidth]{'+path+r'}}\par')
        elif line.startswith('|'):
            rows = [line]
            assert lines.pop(0).startswith('|---')
            while lines and lines[0].startswith('|'):
                rows.append(lines.pop(0))
            count = line.count('|')-1
            size = r'\footnotesize' if count>=7 else r'\small'
            out.append(r'\par{\sffamily'+size+r'\setlength{\tabcolsep}{2pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+(count-1)*'r'+r'@{}}\toprule')
            for n,row in enumerate(rows):
                cells = [inline(x.strip()) for x in row[1:-1].split('|')]
                assert len(cells)==count, row
                if n==0:
                    cells = [r'\textbf{'+c+'}' for c in cells]
                out.append(' & '.join(cells)+r'\\'+(r'\midrule' if n==0 else ''))
            out.append(r'\bottomrule\end{tabular*}}\par')
        else:
            out.append(inline(line)+r'\par')
    return '\n'.join(out+[r'\end{document}',''])


if __name__ == '__main__':
    base.with_suffix('.tex').write_text(render())
