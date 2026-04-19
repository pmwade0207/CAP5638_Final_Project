import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
import networkx as nx
import matplotlib.pyplot as plt

# 1. Load and Preprocess
df = pd.read_parquet("chicago_crimes_with_severity.parquet")

# Binning logic
df['hour'] = df['date'].dt.hour
df['time_of_day'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24], 
                           labels=['Night', 'Morning', 'Afternoon', 'Evening'], right=False)

df['severity_level'] = pd.cut(df['severity_score'], bins=[0, 4, 7, 10.1], 
                              labels=['Low_Severity', 'Med_Severity', 'High_Severity'])

# 2. Feature Engineering & Memory Optimization
top_locations = df['location_description'].value_counts().nlargest(25).index
df['location_feat'] = df['location_description'].apply(lambda x: x if x in top_locations else 'OTHER_LOCATION')
df['district'] = df['district'].astype(str)

basket_data = df[['district', 'location_feat', 'arrest', 'domestic', 'time_of_day', 'severity_level']].dropna()
basket_sets = pd.get_dummies(basket_data)

# 3. FP-Growth Mining
print("Starting FP-Growth mining...")
frequent_itemsets = fpgrowth(basket_sets, min_support=0.001, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=2.0)

# Filter for High Severity outcomes (Target-Centric)
target_node_name = "severity_level_High_Severity"
high_lift_rules = rules[
    (rules['consequents'].apply(lambda x: len(x) == 1 and target_node_name in str(x))) &
    (rules['antecedents'].apply(lambda x: len(x) >= 2)) 
].sort_values('lift', ascending=False).head(15)

# 4. Visualization (Webbed Graph with Apriori Styling)
G = nx.DiGraph()

for _, row in high_lift_rules.iterrows():
    antecedents = list(row['antecedents'])
    consequent = list(row['consequents'])[0]
    
    # WEB LOGIC: Connect predictors to each other to form the "Web"
    for i in range(len(antecedents)):
        # Connect antecedent to the target (Red Curves)
        G.add_edge(antecedents[i], consequent, lift=row['lift'])
        
        # Connect antecedents to each other (Grey Arrows/Webbing)
        for j in range(i + 1, len(antecedents)):
            G.add_edge(antecedents[i], antecedents[j], lift=row['lift'] * 0.5)

if len(G.nodes()) > 0:
    fig = plt.figure(figsize=(16, 10), facecolor='white')
    pos = nx.spring_layout(G, k=1.2, iterations=150, seed=42)

    # Styling using your specific parameters
    node_colors = ["#FFA500" if target_node_name in node else "#6BAED6" for node in G.nodes()]
    node_sizes = [3500 if target_node_name in node else 1400 for node in G.nodes()]
    
    # Identify edge types for color/width styling
    edge_colors = []
    edge_widths = []
    for u, v in G.edges():
        if v == target_node_name:
            edge_colors.append("red") # Leads to High Severity
            edge_widths.append(G[u][v]['lift'] * 1.8)
        else:
            edge_colors.append("gray") # Internal "Web" connection
            edge_widths.append(1.5)

    # Drawing
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                           alpha=0.9, edgecolors="black", linewidths=1.2)
    
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=edge_colors,
                           alpha=0.5, arrows=True, arrowsize=20, 
                           connectionstyle="arc3,rad=0.15") # Curved edges for the web look

    # Labels
    labels = {node: node.split('_')[-1] for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight="bold")

    plt.title("FP-Growth: Predictors of High Severity Crimes", fontsize=20, fontweight="bold", pad=25)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("chicago_crime_fpgrowth_network.png", dpi=300, bbox_inches='tight')
    plt.show()

# 5. Rule Card Generation
risk_table = []
for _, row in high_lift_rules.iterrows():
    risk_table.append({
        "Risk Profile": ", ".join([i.split('_')[-1] for i in row['antecedents']]),
        "Outcome": str(list(row['consequents'])[0]).split('_')[-1],
        "Lift": round(row['lift'], 2),
        "Confidence": f"{round(row['confidence'] * 100, 1)}%"
    })

print("\n--- ACTIONABLE RISK PROFILES (FP-GROWTH WEB) ---")
print(pd.DataFrame(risk_table).to_string(index=False))