import pandas as pd
import numpy as np

# Load the dataset
data = pd.read_csv('C:\\Users\\admin\\Desktop\\bio-end-sem\\archive\\metadata.csv')

# Replace '>256' with a numerical value, 257, and convert columns to numeric types
data.replace('>256', 257, inplace=True)

# Convert relevant columns to numeric, forcing errors to NaN
for col in ['Azithromycin', 'Ciprofloxacin', 'Ceftriaxone', 'Cefixime', 'Tetracycline', 'Penicillin']:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Fill NaN values with the median of each column
for col in ['Azithromycin', 'Ciprofloxacin', 'Ceftriaxone', 'Cefixime', 'Tetracycline', 'Penicillin']:
    data[col].fillna(data[col].median(), inplace=True)

# Calculate the average resistance level for each antibiotic in each country
resistance_levels = data.groupby('Country')[['Azithromycin', 'Ciprofloxacin', 'Ceftriaxone', 'Cefixime', 'Tetracycline', 'Penicillin']].mean()

# Determine the most resistant antibiotic for each country
most_resistant_antibiotic = resistance_levels.idxmax(axis=1)

# Combine the average resistance levels and the most resistant antibiotic into a final DataFrame
resistance_levels['Most_Resistant_Antibiotic'] = most_resistant_antibiotic

# Set display options to show all rows
pd.set_option('display.max_rows', None)

# Display the results
print("Average resistance level for each antibiotic by country:")
print(resistance_levels)

# Save the results to a CSV file
resistance_levels.to_csv('most_resistant_antibiotic_by_country.csv')
