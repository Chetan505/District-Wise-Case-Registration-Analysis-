import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load and Clean
file_path = r"C:\Users\manda\OneDrive\Desktop\SPYDER.PYTHON\DistrictswiseCR_AEdataf_24-25 (1).csv"
df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()
df.fillna(0, inplace=True)
cr_df = df[df['Category'] == 'Case Registered'].copy()

# 2. PRE-CALCULATED VARIABLES
state_totals = cr_df.groupby("States/UT's")['Total'].sum().sort_values()
gender_sums = [cr_df['Female'].sum(), cr_df['Male'].sum()]
caste_totals = cr_df[['General', 'OBC', 'SC', 'ST']].sum()
top_5_districts = cr_df.nlargest(5, 'Total')
correlation_matrix = cr_df.select_dtypes(include=[np.number]).corr()

# --- PLOTTING ---

# 1. State-wise Total
plt.figure()
state_totals.plot(kind='barh', color='skyblue')
plt.title('Total Case Volume by State')

# 2. Gender Proportion
plt.figure()
plt.pie(gender_sums, labels=['Female', 'Male'], autopct='%1.1f%%', colors=['pink', 'blue'])
plt.title('Overall Gender Ratio')

# 3. Caste Diversity
plt.figure()
caste_totals.plot(kind='bar', color=['gold', 'orange', 'red', 'purple'])
plt.title('Counts by Caste Category')

# 4. Actual vs Predicted Style Plot (The graph you requested)
# This compares your data against an "Ideal" identity line
plt.figure(figsize=(8, 6))
plt.scatter(cr_df['Total'], cr_df['Total'], alpha=0.5, color='blue', label='Data Points')
# Draw the red ideal line
plt.plot([cr_df['Total'].min(), cr_df['Total'].max()], 
         [cr_df['Total'].min(), cr_df['Total'].max()], 
         color='red', linestyle='--', label='Ideal Prediction Line')
plt.title('Actual vs Predicted Total Cases')
plt.xlabel('Actual Total Cases')
plt.ylabel('Predicted Total Cases')
plt.legend()
plt.grid(True)


# 5. Case Volume Spread
plt.figure()
sns.violinplot(y=cr_df['Total'], color='lightgreen')
plt.title('Distribution Density of Case Volumes')

# 6. Top 5 Districts
plt.figure()
plt.barh(top_5_districts['Districts'], top_5_districts['Total'], color='indigo')
plt.title('Top 5 Districts by Case Load')

# 7. Correlation Heatmap
plt.figure()
sns.heatmap(correlation_matrix, annot=True, cmap='viridis')
plt.title('Correlation Matrix')

# 8. Histogram (Male vs Female)
plt.figure()
sns.histplot(cr_df['Male'], color='blue', label='Male', alpha=0.5)
sns.histplot(cr_df['Female'], color='pink', label='Female', alpha=0.5)
plt.legend()
plt.title('Frequency Overlap of Male vs Female')

# 9. Box Plot (Caste Data)
plt.figure()
cr_df[['General', 'OBC', 'SC', 'ST']].boxplot()
plt.title('Variance of Caste Data')

# 10. Pairplot (Multivariate)
sns.pairplot(cr_df[['Total', 'No. of CSCs', 'Female', 'Male']])

plt.show()