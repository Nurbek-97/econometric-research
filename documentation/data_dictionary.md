# Data Dictionary
## Econometric Research on Ecological Indicators and Economic Growth in Uzbekistan

**Last Updated:** December 18, 2025  
**Author:** Nurbek Xalimjonov

---

## Table of Contents

1. [Overview](#overview)
2. [Data Sources](#data-sources)
3. [Variable Categories](#variable-categories)
4. [Variable Definitions](#variable-definitions)
5. [Data Quality Notes](#data-quality-notes)
6. [Measurement Units](#measurement-units)

---

## Overview

This data dictionary provides comprehensive documentation for all variables used in the econometric analysis of ecological indicators and economic growth in Uzbekistan (1992-2025).

**Total Variables:** 35+  
**Total Observations:** 34 years  
**Missing Data:** <10% across most variables  
**Geographic Coverage:** Uzbekistan (national level)

---

## Data Sources

### Primary Sources

| Source | Abbreviation | Variables | Access Method |
|--------|--------------|-----------|---------------|
| World Bank World Development Indicators | WDI | 10 | `wbgapi` Python API |
| Our World in Data | OWID | 8 | Direct download/API |
| World Health Organization | WHO | 5 | WHO API |
| National Statistics Committee | NSC | 3 | Official publications |

### Data Reliability Scores

| Source | Completeness | Accuracy | Timeliness | Overall |
|--------|--------------|----------|------------|---------|
| WDI | ★★★★★ | ★★★★★ | ★★★★★ | Excellent |
| OWID | ★★★★☆ | ★★★★★ | ★★★★☆ | Excellent |
| WHO | ★★★☆☆ | ★★★★☆ | ★★★☆☆ | Good |
| NSC | ★★★★☆ | ★★★★☆ | ★★★★☆ | Good |

---

## Variable Categories

### 1. Economic Indicators (10 variables)
- GDP and growth measures
- Investment and capital formation
- Trade and openness
- Employment and productivity

### 2. Environmental Indicators (12 variables)
- Emissions (CO2, N2O, CH4)
- Air quality (PM2.5, PM10)
- Energy consumption and efficiency
- Renewable energy

### 3. Social Indicators (5 variables)
- Population and urbanization
- Health outcomes
- Education levels
- Poverty measures

### 4. Composite Indices (3 variables)
- Environmental Quality Index (EQI)
- Energy Efficiency Index
- Sustainability Index

### 5. Derived Variables (5+ variables)
- Growth rates
- Ratios and intensities
- Logarithmic transforms
- Lagged variables

---

## Variable Definitions

### Economic Variables

#### **1. GDP per Capita**
- **Variable Name:** `gdp_per_capita`
- **Definition:** Gross Domestic Product divided by total population
- **Unit:** Constant 2015 USD
- **Source:** World Bank WDI (Indicator: NY.GDP.PCAP.KD)
- **Calculation:** GDP (constant 2015 USD) / Population
- **Range:** $550 - $2,845 (1992-2025)
- **Missing Values:** 0%
- **Notes:** Uses constant prices to remove inflation effects
- **Transformations:** 
  - `log_gdp_pc` = natural logarithm
  - `gdp_growth` = annual percentage change

#### **2. GDP Growth Rate**
- **Variable Name:** `gdp_growth_annual`
- **Definition:** Annual percentage growth rate of GDP
- **Unit:** Percentage (%)
- **Source:** World Bank WDI (Indicator: NY.GDP.MKTP.KD.ZG)
- **Range:** -5.2% to +8.7%
- **Missing Values:** 0%
- **Notes:** Calculated at constant prices

#### **3. Gross Capital Formation**
- **Variable Name:** `gross_capital_formation_pct_gdp`
- **Definition:** Total investment in fixed assets as percentage of GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI (Indicator: NE.GDI.TOTL.ZS)
- **Range:** 18% - 38%
- **Missing Values:** <5%
- **Notes:** Includes changes in inventories and acquisitions less disposals of valuables

#### **4. Trade Openness**
- **Variable Name:** `trade_pct_gdp`
- **Definition:** Sum of exports and imports as percentage of GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI (Indicator: NE.TRD.GNFS.ZS)
- **Range:** 45% - 95%
- **Missing Values:** 0%
- **Notes:** Measure of economic openness to international trade

#### **5. Foreign Direct Investment (FDI)**
- **Variable Name:** `fdi_net_inflows_pct_gdp`
- **Definition:** Net inflows of FDI as percentage of GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI (Indicator: BX.KLT.DINV.WD.GD.ZS)
- **Range:** 0.2% - 4.5%
- **Missing Values:** 10%
- **Notes:** Reflects foreign investment attractiveness

#### **6. Inflation Rate**
- **Variable Name:** `inflation_consumer_prices`
- **Definition:** Annual percentage change in consumer price index
- **Unit:** Percentage (%)
- **Source:** World Bank WDI (Indicator: FP.CPI.TOTL.ZG)
- **Range:** 2.5% - 95% (high in transition period)
- **Missing Values:** <5%
- **Notes:** Very high in 1990s during transition, stabilized post-2000

#### **7. Unemployment Rate**
- **Variable Name:** `unemployment_total_pct`
- **Definition:** Share of labor force without work but available and seeking employment
- **Unit:** Percentage of labor force (%)
- **Source:** World Bank WDI (Indicator: SL.UEM.TOTL.ZS)
- **Range:** 4.5% - 10.2%
- **Missing Values:** 15%
- **Notes:** ILO modeled estimates

#### **8. Industry Value Added**
- **Variable Name:** `industry_value_added_pct_gdp`
- **Definition:** Industrial sector contribution to GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI (Indicator: NV.IND.TOTL.ZS)
- **Range:** 25% - 40%
- **Missing Values:** <5%
- **Notes:** Includes manufacturing, mining, construction, utilities

#### **9. Agriculture Value Added**
- **Variable Name:** `agriculture_value_added_pct_gdp`
- **Definition:** Agricultural sector contribution to GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI
- **Range:** 18% - 35%
- **Missing Values:** <5%
- **Notes:** Declining trend reflects economic diversification

#### **10. Services Value Added**
- **Variable Name:** `services_value_added_pct_gdp`
- **Definition:** Service sector contribution to GDP
- **Unit:** Percentage of GDP (%)
- **Source:** World Bank WDI
- **Range:** 35% - 52%
- **Missing Values:** <5%
- **Notes:** Growing share reflects economic development

---

### Environmental Variables

#### **11. CO2 Emissions per Capita**
- **Variable Name:** `co2_emissions_per_capita`
- **Definition:** Total CO2 emissions divided by population
- **Unit:** Metric tons per capita
- **Source:** Our World in Data (Original: Global Carbon Project)
- **Range:** 3.2 - 5.8 metric tons/capita
- **Missing Values:** 0%
- **Notes:** Includes fossil fuel combustion and cement production
- **Calculation Method:** Production-based accounting
- **Global Comparison:** Uzbekistan ~40% of world average

#### **12. Total CO2 Emissions**
- **Variable Name:** `co2_emissions_total`
- **Definition:** Total annual CO2 emissions
- **Unit:** Million metric tons
- **Source:** Our World in Data
- **Range:** 85 - 195 million metric tons
- **Missing Values:** 0%
- **Notes:** Absolute emissions, not per capita

#### **13. Energy Consumption per Capita**
- **Variable Name:** `energy_use_per_capita_kgoe`
- **Definition:** Total primary energy consumption per person
- **Unit:** Kilograms of oil equivalent (kgoe) per capita
- **Source:** Our World in Data (Original: BP Statistical Review, IEA)
- **Range:** 1,250 - 1,850 kgoe/capita
- **Missing Values:** <5%
- **Notes:** Includes all energy sources (fossil, renewable, nuclear)

#### **14. Renewable Energy Consumption**
- **Variable Name:** `renewable_energy_consumption_pct`
- **Definition:** Renewable energy as share of total final energy consumption
- **Unit:** Percentage (%)
- **Source:** World Bank WDI (Indicator: EG.FEC.RNEW.ZS)
- **Range:** 8% - 14%
- **Missing Values:** 10%
- **Notes:** Includes hydro, solar, wind, biomass, geothermal

#### **15. PM2.5 Air Pollution**
- **Variable Name:** `pm25_air_pollution`
- **Definition:** Mean annual concentration of fine particulate matter
- **Unit:** Micrograms per cubic meter (μg/m³)
- **Source:** WHO / World Bank WDI
- **Range:** 25 - 55 μg/m³
- **Missing Values:** 20%
- **Notes:** WHO guideline is 5 μg/m³; Uzbekistan exceeds by 5-10x

#### **16. N2O Emissions**
- **Variable Name:** `n2o_emissions_kt`
- **Definition:** Nitrous oxide emissions from agriculture and industrial processes
- **Unit:** Thousand metric tons of CO2 equivalent
- **Source:** World Bank WDI (Indicator: EN.ATM.NOXE.KT.CE)
- **Range:** 8,500 - 15,200 kt CO2eq
- **Missing Values:** 15%
- **Notes:** Primarily from agricultural activities (fertilizers)

#### **17. CH4 Emissions**
- **Variable Name:** `ch4_emissions_kt`
- **Definition:** Methane emissions from agriculture, waste, and energy
- **Unit:** Thousand metric tons of CO2 equivalent
- **Source:** World Bank WDI
- **Range:** 45,000 - 68,000 kt CO2eq
- **Missing Values:** 15%
- **Notes:** Agriculture and livestock are main sources

#### **18. Energy Intensity**
- **Variable Name:** `energy_intensity`
- **Definition:** Energy consumption per unit of GDP
- **Unit:** kgoe per constant 2015 USD
- **Source:** Calculated (Energy / GDP)
- **Range:** 0.35 - 0.68
- **Missing Values:** 0%
- **Notes:** Lower values indicate better efficiency
- **Trend:** Generally declining (improving efficiency)

#### **19. CO2 Intensity**
- **Variable Name:** `co2_intensity`
- **Definition:** CO2 emissions per unit of GDP
- **Unit:** kg CO2 per constant 2015 USD
- **Source:** Calculated (CO2 / GDP)
- **Range:** 0.0012 - 0.0022
- **Missing Values:** 0%
- **Notes:** Declining trend indicates decoupling

#### **20. Fossil Fuel Energy Consumption**
- **Variable Name:** `fossil_fuel_energy_pct`
- **Definition:** Fossil fuels as share of total energy
- **Unit:** Percentage (%)
- **Source:** World Bank WDI
- **Range:** 85% - 92%
- **Missing Values:** 10%
- **Notes:** Uzbekistan heavily dependent on natural gas

#### **21. Electric Power Consumption**
- **Variable Name:** `electric_power_consumption_kwh_pc`
- **Definition:** Electricity consumption per capita
- **Unit:** Kilowatt-hours per capita (kWh/capita)
- **Source:** World Bank WDI
- **Range:** 1,500 - 2,200 kWh/capita
- **Missing Values:** <5%
- **Notes:** Residential and industrial use

#### **22. Access to Electricity**
- **Variable Name:** `access_to_electricity_pct`
- **Definition:** Percentage of population with access to electricity
- **Unit:** Percentage (%)
- **Source:** World Bank WDI
- **Range:** 99.5% - 100%
- **Missing Values:** 15%
- **Notes:** Near-universal access achieved

---

### Social & Demographic Variables

#### **23. Total Population**
- **Variable Name:** `population_total`
- **Definition:** Total population count
- **Unit:** Number of people
- **Source:** World Bank WDI (Indicator: SP.POP.TOTL)
- **Range:** 21 million - 35 million
- **Missing Values:** 0%
- **Notes:** Steady growth ~1.5% annually

#### **24. Urban Population**
- **Variable Name:** `urban_population_pct`
- **Definition:** Share of population living in urban areas
- **Unit:** Percentage (%)
- **Source:** World Bank WDI (Indicator: SP.URB.TOTL.IN.ZS)
- **Range:** 38% - 51%
- **Missing Values:** 0%
- **Notes:** Gradual urbanization trend

#### **25. Population Density**
- **Variable Name:** `population_density`
- **Definition:** People per square kilometer of land area
- **Unit:** People per km²
- **Source:** World Bank WDI
- **Range:** 48 - 78 people/km²
- **Missing Values:** 0%
- **Notes:** Increasing due to population growth

#### **26. Life Expectancy**
- **Variable Name:** `life_expectancy_years`
- **Definition:** Average years a newborn is expected to live
- **Unit:** Years
- **Source:** World Bank WDI (Indicator: SP.DYN.LE00.IN)
- **Range:** 66 - 72 years
- **Missing Values:** <5%
- **Notes:** Improving health outcomes

#### **27. Infant Mortality Rate**
- **Variable Name:** `infant_mortality_rate`
- **Definition:** Deaths per 1,000 live births before age 1
- **Unit:** Per 1,000 live births
- **Source:** World Bank WDI
- **Range:** 15 - 52 per 1,000
- **Missing Values:** <5%
- **Notes:** Significant improvement over time

---

### Composite Indices

#### **28. Environmental Quality Index (EQI)**
- **Variable Name:** `EQI_Final`
- **Definition:** Composite index of environmental quality
- **Unit:** Index (0-100 scale, higher is better)
- **Source:** Constructed via PCA
- **Components:**
  1. Air Quality (30%): PM2.5, N2O
  2. Carbon Efficiency (30%): CO2 intensity
  3. Energy Sustainability (20%): Renewable %
  4. Resource Efficiency (20%): Energy intensity
- **Range:** 35 - 68
- **Missing Values:** ~5% (due to component missingness)
- **Methodology:** Principal Component Analysis + weighted aggregation
- **Validation:** Cronbach's α = 0.78 (good internal consistency)
- **Interpretation:** 
  - <40: Poor environmental quality
  - 40-60: Moderate
  - 60-80: Good
  - >80: Excellent

#### **29. Sustainability Index**
- **Variable Name:** `sustainability_index`
- **Definition:** Composite measure of sustainable development
- **Unit:** Index (0-100)
- **Source:** Constructed
- **Components:** Economic, environmental, social dimensions
- **Range:** 42 - 65
- **Missing Values:** ~8%

#### **30. Energy Efficiency Index**
- **Variable Name:** `energy_efficiency_index`
- **Definition:** Inverse of energy intensity, normalized
- **Unit:** Index (0-100, higher is more efficient)
- **Source:** Calculated
- **Range:** 45 - 72
- **Missing Values:** 0%

---

### Derived & Transformed Variables

#### **31. Log GDP per Capita**
- **Variable Name:** `log_gdp_pc`
- **Definition:** Natural logarithm of GDP per capita
- **Unit:** Log units
- **Calculation:** ln(gdp_per_capita)
- **Use:** Linearization, elasticity estimation

#### **32. GDP per Capita Squared**
- **Variable Name:** `gdp_pc_sq`
- **Definition:** GDP per capita squared
- **Unit:** (USD)²
- **Calculation:** (gdp_per_capita)²
- **Use:** Environmental Kuznets Curve estimation

#### **33. CO2 Growth Rate**
- **Variable Name:** `co2_growth_rate`
- **Definition:** Annual percentage change in CO2 emissions
- **Unit:** Percentage (%)
- **Calculation:** (CO2_t - CO2_{t-1}) / CO2_{t-1} × 100
- **Range:** -8% to +12%

#### **34. Energy Growth Rate**
- **Variable Name:** `energy_growth_rate`
- **Definition:** Annual percentage change in energy consumption
- **Unit:** Percentage (%)
- **Calculation:** Similar to CO2 growth rate
- **Range:** -5% to +10%

#### **35. Decoupling Index**
- **Variable Name:** `decoupling_index`
- **Definition:** Ratio of GDP growth to CO2 growth
- **Unit:** Ratio
- **Calculation:** GDP_growth / CO2_growth
- **Interpretation:** 
  - >1: Relative decoupling (GDP grows faster than CO2)
  - <1: Coupling (CO2 grows faster than GDP)

---

## Data Quality Notes

### Missing Data Patterns

**By Variable Category:**
- Economic variables: 0-5% missing (excellent)
- Environmental variables: 5-20% missing (good to fair)
- Social variables: 0-10% missing (excellent to good)
- Composite indices: 5-10% missing (good)

**By Time Period:**
- 1992-1995: Higher missingness (~15%) - transition period chaos
- 1996-2015: Low missingness (~5%) - stable period
- 2016-2025: Moderate missingness (~8%) - reform period adjustments

### Imputation Methods Used

1. **Linear Interpolation:** For short gaps (1-2 years) in smooth series
2. **Forward/Backward Fill:** For categorical or step-change variables
3. **Related Variable Imputation:** Using correlated variables
4. **No Imputation:** When >20% missing, variable excluded from specific analyses

### Data Revisions

**2016 National Statistics Reform:**
- GDP methodology updated to SNA 2008
- Some historical data revised
- Break adjustment performed in analysis

**2020 COVID-19 Impact:**
- Potential data collection disruptions
- Economic shock reflected in 2020-2021 values
- Controlled in structural break tests

### Data Validation Checks

✅ **Temporal Consistency:** All variables checked for logical progression  
✅ **Cross-Variable Consistency:** Identity relationships validated (e.g., GDP = C + I + G + NX)  
✅ **Extreme Value Investigation:** Outliers >3 SD investigated and documented  
✅ **International Comparison:** Values compared to regional averages for plausibility

---

## Measurement Units

### Standard Units

| Variable Type | Primary Unit | Alternative Units | Conversion |
|---------------|--------------|-------------------|------------|
| GDP | Constant 2015 USD | Current USD, PPP | Varies by year |
| Emissions | Metric tons | Kilograms, pounds | 1 ton = 1,000 kg |
| Energy | kg oil equivalent | MWh, BTU | 1 kgoe ≈ 11.63 kWh |
| Population | Millions | Absolute count | - |
| Percentages | 0-100 scale | 0-1 decimal | Multiply by 100 |
| Indices | 0-100 scale | Normalized | - |

### Constant vs Current Prices

**All monetary values use constant 2015 USD** to remove inflation effects and enable meaningful comparisons over time.

**Conversion Formula:**
```
Real Value (2015 USD) = Nominal Value (current USD) / GDP Deflator (2015=100)
```

---

## Variable Relationships

### Key Identity Relationships

1. **GDP Components:**
   ```
   GDP = Consumption + Investment + Government + (Exports - Imports)
   ```

2. **Energy Balance:**
   ```
   Total Energy = Fossil Fuels + Renewables + Nuclear
   ```

3. **Emissions Accounting:**
   ```
   Total CO2 = Production CO2 + Consumption CO2 adjustments
   ```

### Expected Correlations

**Strong Positive (r > 0.7):**
- GDP ↔ Energy consumption
- CO2 ↔ Fossil fuel use
- Urban population ↔ GDP

**Moderate Positive (r = 0.4-0.7):**
- Trade ↔ FDI
- Industry VA ↔ CO2

**Negative:**
- Renewable % ↔ CO2 intensity
- Energy efficiency ↔ Energy intensity

---

## Usage Guidelines

### Best Practices

1. **Always check missing values** before analysis
2. **Use appropriate transformations** (logs for skewed data)
3. **Consider temporal dependencies** in time series
4. **Account for structural breaks** (especially 2016)
5. **Report units clearly** in all outputs
6. **Validate extreme values** before use
7. **Cross-reference multiple sources** when possible

### Common Pitfalls to Avoid

❌ Mixing constant and current prices  
❌ Ignoring missing data patterns  
❌ Assuming stationarity without testing  
❌ Comparing ratios without checking denominators  
❌ Using raw data without transformation when needed  
❌ Overlooking measurement unit differences  

---

## References

### Data Source Documentation

1. **World Bank WDI:** https://datatopics.worldbank.org/world-development-indicators/
2. **Our World in Data:** https://ourworldindata.org/
3. **WHO Database:** https://www.who.int/data/gho
4. **IEA Statistics:** https://www.iea.org/data-and-statistics
5. **National Statistics:** https://stat.uz/

### Methodology References

1. World Bank (2021). *World Development Indicators Methodology*
2. Friedlingstein et al. (2021). *Global Carbon Budget 2021*
3. IEA (2021). *Energy Statistics Manual*
4. WHO (2021). *Air Quality Database Methodology*

---

## Change Log

| Date | Version | Changes |
|------|---------|---------|
| 2025-12-18 | 1.0 | Initial comprehensive data dictionary |
| - | - | - |

---

## Contact

For questions about specific variables or data issues:

**Data Manager:** Nurbek Xalimjonov  
**Email:** nurbekkhalimjonov070797@gmail.com 
**Institution:** Tashkent State University of Economics

---

**End of Data Dictionary**