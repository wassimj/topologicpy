"""Regenerate portable construction resource data with OpenStudio 3.11.0 SDK."""
import argparse
from topologicpy.ThermalResources import build_construction_catalogue

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets")
    p.add_argument("output")
    args=p.parse_args()
    result=build_construction_catalogue(args.assets,args.output)
    print("Generated",len(result["archetypes"]),"archetypes.")
