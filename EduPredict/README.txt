EduPredict: how to run

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run these commands one by one:

   pip install -r requirements.txt
   python train.py
   streamlit run app.py

The website opens in your browser (http://localhost:8501).

Files
  students.csv      data of 395 students
  train.py          trains and tests the model
  app.py            the website and database
  requirements.txt  Python libraries needed

Data: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C5TG7T (CC BY 4.0)
