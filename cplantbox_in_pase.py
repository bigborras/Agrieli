from pase.CROPS.CPlantBox import plantbox as pb
from pase.CROPS.CPlantBox.src.visualisation import vtk_plot as vp

rs = pb.Plant()

# Open plant and root parameter from a file
path = "pase/CROPS/CPlantBox/modelparameter/structural/rootsystem/"
name = "Anagallis_femina_Leitner_2010"
rs.readParameters(path + name + ".xml")

# stem = pb.StemRandomParameter(rs)
# stem.subType = 1
# rs.setOrganRandomParameter(stem)

# Initialize
rs.initialize()

for p in rs.getOrganRandomParameter(pb.root):
    print(p.subType)
    print(p.name)

# rs.writeParameters("test.xml")

# Simulate
rs.simulate(30, True)

# for o in rs.getOrgans():
#     print(o.param())

# Export final result (as vtp)
# rs.write("results/example_1a.vtp")

# Plot, using vtk
vp.plot_roots(rs, "subType")
