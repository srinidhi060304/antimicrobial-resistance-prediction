import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
from tabulate import tabulate

# Load and preprocess data
data = pd.read_csv('C:\\Users\\admin\\Desktop\\bio-end-sem\\archive\\metadata.csv')
lab = LabelEncoder()
for i in data.columns.values:
    data[i] = lab.fit_transform(data[i])

# Fill missing values based on skewness
for i in data.columns.values:
    if data[i].skew() > 0:
        data[i] = data[i].fillna(data[i].mean())
    elif data[i].skew() < 0:
        data[i] = data[i].fillna(data[i].median())

# Create a list for category counts
category_counts = []

for i in data.columns.values:
    if len(data[i].value_counts()) <= 10:
        for index, value in data[i].value_counts().items():
            category_counts.append({'Category': f"{index} ({i})", 'Count': value})

# Convert the list to a DataFrame
category_counts_df = pd.DataFrame(category_counts)

# Sorting and plotting as a bar chart
category_counts_df.sort_values(by='Count', ascending=False, inplace=True)
plt.figure(figsize=(12, 8))
plt.bar(category_counts_df['Category'], category_counts_df['Count'], color='skyblue')
plt.title('Category Distribution')
plt.xticks(rotation=90)  # Rotate labels for better visibility
plt.ylabel('Counts')
plt.xlabel('Categories')
plt.tight_layout()
plt.show()

# Check which columns exist in the DataFrame
columns_to_drop = ['year', 'continent', 'country']
existing_columns_to_drop = [col for col in columns_to_drop if col in data.columns]

# Exclude specific columns for box plot
data_filtered = data.drop(columns=existing_columns_to_drop)
melted_data = pd.melt(data_filtered)
filtered_box_data = melted_data.groupby('variable').filter(lambda x: len(x) > 1)

# Combined Box Plot using seaborn
plt.figure(figsize=(20, 10))
sns.boxplot(data=filtered_box_data, x='variable', y='value', palette="viridis")
plt.xticks(rotation=90)
plt.ylim(filtered_box_data['value'].quantile(0.01), filtered_box_data['value'].quantile(0.99))  # Adjust y-axis
plt.title('Combined Box Plot for Selected Features')
plt.tight_layout()  # Adjust layout
plt.show()

# Spearman's and Pearson's Correlation Comparison
spearman_corr = data_filtered.corr(method='spearman').unstack().reset_index()
spearman_corr.columns = ['Variable 1', 'Variable 2', 'Spearman']

pearson_corr = data_filtered.corr().unstack().reset_index()
pearson_corr.columns = ['Variable 1', 'Variable 2', 'Pearson']

# Merge the two correlation DataFrames
combined_corr = pd.merge(spearman_corr, pearson_corr, on=['Variable 1', 'Variable 2'])

# Filter out self-correlations and redundant pairs
combined_corr = combined_corr[combined_corr['Variable 1'] != combined_corr['Variable 2']]
combined_corr = combined_corr.drop_duplicates(subset=['Variable 1', 'Variable 2'])

# Print the table in the console
print("Correlation Coefficients:\n")
print(tabulate(combined_corr, headers='keys', tablefmt='pretty'))

# Filter out near-zero correlations
threshold = 0.2
significant_corr = combined_corr[(combined_corr['Spearman'].abs() >= threshold) | (combined_corr['Pearson'].abs() >= threshold)]

# Prepare data for bar plot
melted_corr = significant_corr.melt(id_vars=['Variable 1', 'Variable 2'], value_vars=['Spearman', 'Pearson'], var_name='Type', value_name='Correlation')

# Grouped Bar Plot for Correlations using seaborn
plt.figure(figsize=(20, 10))
sns.barplot(data=melted_corr, x='Variable 1', y='Correlation', hue='Type', palette='coolwarm')
plt.xticks(rotation=90)
plt.title('Comparison of Significant Spearman and Pearson Correlations')
plt.tight_layout()
plt.show()

# Optional: Interactive Box Plot using Plotly
fig = px.box(filtered_box_data, x='variable', y='value', color='variable', title='Interactive Box Plot for Selected Features')
fig.show()
