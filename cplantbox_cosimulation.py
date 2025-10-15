from pase.CROPS.cplantbox_deal_fork import plantbox as pb
from pase.CROPS.cplantbox_deal_fork.src.visualisation import vtk_plot as vp

rs = pb.Plant()

# Open plant and root parameter from a file
# path = "../../modelparameter/structural/rootsystem/"
path = "pase/CROPS/cplantbox_deal_fork/modelparameter/structural/rootsystem/"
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

rs.writeParameters("test.xml")

# Simulate
rs.simulate(30, True)

# Plot, using vtk
vp.plot_roots(rs, "subType")
