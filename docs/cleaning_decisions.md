# Cleaning decisions — Member 2

Every decision taken in `notebooks/02_data_cleaning.ipynb`, with the number of rows it affected.

| Column | Problem found | Action taken | Reason | Rows affected |
|---|---|---|---|---|
| Landsize | Values above 10,000 m2 | Row removed | Impossible for a residential listing in Melbourne | 26 |
| BuildingArea | 0 or above 1,000 m2 | Row removed | Impossible for a residential listing | 25 |
| Bedroom2 | Value of 20 bedrooms | Row removed | Data-entry error, no such dwelling | 1 |
| BuildingArea | Values under 20 m2 | Set to missing, then imputed | Too small to be a real dwelling | 76 |
| BuildingArea | Missing values | Filled with the median of Type + Rooms, then Type | Group-wise imputation keeps the value close to comparable homes instead of one global number | 6509 |
| Landsize | Zero for houses and townhouses | Set to missing, then imputed by Type + Rooms | A house has land, so zero means the value was not recorded | 309 |
| Car | Missing values | Filled with the median | Small number of rows, median is a sensible garage count | 62 |
| CouncilArea | Missing values | Filled with the category "Unknown" | Categorical column, and dropping the rows would lose real listings | 1349 |
| Postcode | Missing value | Filled with the median, cast to integer | Postcode is a numeric category | 0 |
| YearBuilt | Missing values | Column dropped | Too incomplete to be usable; BuildingArea and Type carry the same signal | 5361 |
| SellerG | Same sale recorded by two agencies | Duplicate row removed | Identical property, price and date; only the agency differs | 1 |
| Price | Values under 10,000 | Row removed | Not a real sale price | 0 |
| BuildingArea | Extreme high values (IQR rule) | Capped at the IQR upper bound | More likely a data-entry error than a real dwelling; capping keeps the row | 500 |
| Landsize | Extreme high values (99th percentile) | Capped at the 99th percentile | Large blocks of land are real properties; only the extreme tail is suspect | 136 |
| Price | Extreme high values | Kept | Prices are genuinely right-skewed and the luxury segment is a real cluster, not an error | 0 |

**Rows before:** 13580  
**Rows after:** 13528  
**Rows removed:** 52

Class imbalance is not applicable: clustering is unsupervised and there are no labels. The distribution of the key categorical columns (Type, Regionname, CouncilArea) is reported in section 7.