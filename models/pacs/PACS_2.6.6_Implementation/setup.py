from setuptools import setup
from pathlib import Path
root=Path(__file__).parent/'pacs_app'
files=[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc')]
setup(name='pacs-proteomics',version='2.6.6rc1',description='PACS proteomics normalization and joint GMF research software',python_requires='>=3.10,<3.14',packages=['pacs_app'],package_data={'pacs_app':files},include_package_data=True,install_requires=['numpy>=1.26,<3','pandas>=2.2,<3','scipy>=1.12,<2','scikit-learn>=1.4,<2','matplotlib>=3.8,<4','xlsxwriter>=3.2,<4','reportlab>=4.2,<5','openpyxl>=3.1,<4'],entry_points={'console_scripts':['pacs=pacs_app.run_pacs:main']})
