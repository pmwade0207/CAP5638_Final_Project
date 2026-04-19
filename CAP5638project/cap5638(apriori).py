#Imports
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

#Load data
df = pd.read_parquet("chicago_crimes_with_severity.parquet")

#Create Time Bins
df['hour'] = df['date'].dt.hour
df['time_of_day'] = pd.cut(df['hour'],
                           bins=[0, 6, 12, 18, 24],
                           labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                           right=False)

#Create Severity Bins
df['severity_level'] = pd.cut(df['severity_score'],
                              bins=[0, 4, 7, 10.1],
                              labels=['Low_Severity', 'Med_Severity', 'High_Severity'])

#Selected features for association
basket_data = df[[
    'location_description',
    'arrest',
    'domestic',
    'time_of_day',
    'severity_level'
]].dropna()

basket_sets = pd.get_dummies(basket_data)

#Mining Rules
#Combination must appear in at least 0.5% of all crimes
frequent_itemsets = apriori(basket_sets, min_support=0.005, use_colnames=True)

#Generate rules with a Lift threshold > 1.2 (indicating a non-random association)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)

#Filter for rules leading to high severity
target_node_name = "severity_level_High_Severity"
high_lift_rules = rules[
    rules['consequents'].apply(lambda x: target_node_name in str(x))
].sort_values('lift', ascending=False).head(15) #Top 15 for graph

#Graph
G = nx.DiGraph()
for _, row in high_lift_rules.iterrows():
    for antecedent in row['antecedents']:
        for consequent in row['consequents']:
            G.add_edge(
                antecedent,
                consequent,
                lift=row['lift'],
                confidence=row['confidence']
            )

if len(G.nodes()) > 0:
    fig = plt.figure(figsize=(16, 10), facecolor='white')
    pos = nx.spring_layout(G, k=1.5, iterations=100, seed=42)

    #Node/Edge Styling
    node_colors = ["#FFA500" if target_node_name in node else "#6BAED6" for node in G.nodes()]
    node_sizes = [3000 if target_node_name in node else 1200 for node in G.nodes()]
    edge_widths = [G[u][v]['lift'] * 1.8 for u, v in G.edges()]
    edge_colors = ["red" if target_node_name in v else "gray" for u, v in G.edges()]

    #Drawing
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                           alpha=0.9, edgecolors="black", linewidths=1.2)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=edge_colors,
                           alpha=0.6, arrows=True, arrowsize=25, connectionstyle="arc3,rad=0.1")

    labels = {node: node.split('_')[-1] for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight="bold")

    plt.title("Apriori: Predictors of High Severity Crimes", fontsize=20, fontweight="bold", pad=25)
    plt.axis("off")

    #Save to file
    output_image = "chicago_crime_apriori_network.png"
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"Graph successfully saved as: {output_image}")

    #Explicitly close to free up RAM
    plt.close(fig)

    def generate_rule_cards(rules_df):
        cards = []
        for _, row in rules_df.iterrows():
            # Clean up 'frozenset' formatting for the final report
            ante = ", ".join([str(i).split('_')[-1] for i in row['antecedents']])
            cons = ", ".join([str(i).split('_')[-1] for i in row['consequents']])
            
            cards.append({
                "Risk Profile (Context)": ante,
                "Predicted Outcome": cons,
                "Lift": round(row['lift'], 2),
                "Confidence": f"{round(row['confidence'] * 100, 1)}%",
                "Support": f"{round(row['support'] * 100, 3)}%"
            })
        return pd.DataFrame(cards)

    # Convert the top rules into the 'Policy Deliverable' table
    risk_table = generate_rule_cards(high_lift_rules)
    
    print("\n--- PHASE 3: AUDITABLE RISK PROFILES ---")
    print(risk_table.to_string(index=False))

else:
    print("No strong rules found to plot.")