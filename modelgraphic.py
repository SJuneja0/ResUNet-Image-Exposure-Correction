from graphviz import Digraph

# Create a directed graph
dot = Digraph(comment="ResUNet Architecture", format="png")
dot.attr(rankdir="LR", size="10", dpi='300')

# Encoder blocks
dot.node("Input", "Input\n(3x256x256)", shape="box", style="filled", color="lightblue")
dot.node("Enc1", "Enc1\n64 ch", shape="box", style="filled", color="lightgreen")
dot.node("Enc2", "Enc2\n128 ch", shape="box", style="filled", color="lightgreen")
dot.node("Enc3", "Enc3\n256 ch", shape="box", style="filled", color="lightgreen")
dot.node("Enc4", "Enc4\n512 ch", shape="box", style="filled", color="lightgreen")

# Bottleneck
dot.node("Bottleneck", "Bottleneck\n1024 ch", shape="box", style="filled", color="orange")

# Decoder blocks
dot.node("Dec4", "Dec4\n512 ch", shape="box", style="filled", color="pink")
dot.node("Dec3", "Dec3\n256 ch", shape="box", style="filled", color="pink")
dot.node("Dec2", "Dec2\n128 ch", shape="box", style="filled", color="pink")
dot.node("Dec1", "Dec1\n64 ch", shape="box", style="filled", color="pink")

# Output
dot.node("Output", "Output\n(3x256x256)", shape="box", style="filled", color="lightblue")

# Encoder flow
dot.edge("Input", "Enc1")
dot.edge("Enc1", "Enc2")
dot.edge("Enc2", "Enc3")
dot.edge("Enc3", "Enc4")
dot.edge("Enc4", "Bottleneck")

# Decoder flow
dot.edge("Bottleneck", "Dec4")
dot.edge("Dec4", "Dec3")
dot.edge("Dec3", "Dec2")
dot.edge("Dec2", "Dec1")
dot.edge("Dec1", "Output")

# Skip connections
dot.edge("Enc4", "Dec4", style="dashed", color="gray")
dot.edge("Enc3", "Dec3", style="dashed", color="gray")
dot.edge("Enc2", "Dec2", style="dashed", color="gray")
dot.edge("Enc1", "Dec1", style="dashed", color="gray")

# Render the diagram
dot.render("resunet_schematic")