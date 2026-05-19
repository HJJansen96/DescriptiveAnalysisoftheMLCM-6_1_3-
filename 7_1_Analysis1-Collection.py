import sys
import platform
import traceback
import importlib.metadata
import os

def print_diagnostic_info(e):
    """
    Druckt detaillierte System- und Paketinformationen, wenn ein Fehler auftritt.
    """
    print("\n" + "="*30 + " ABSTURZ-DIAGNOSEBERICHT " + "="*30)
    print(f"Ein schwerwiegender Fehler ist aufgetreten: {type(e).__name__}")
    print(f"Fehlermeldung: {e}")
    
    print("\n--- Traceback ---")
    traceback.print_exc()
    
    print("\n--- Systeminformationen ---")
    print(f"Python Version: {sys.version}")
    print(f"Python Ausführungspfad: {sys.executable}")
    print(f"Betriebssystem: {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Aktuelles Arbeitsverzeichnis: {os.getcwd()}")
    
    print("\n--- Python Suchpfade (sys.path) ---")
    print("(Python sucht in dieser Reihenfolge nach Modulen)")
    for path in sys.path:
        print(f"  {path}")

    print("\n--- Paketversionen & Pfade ---")
    packages = ["mesa", "pandas", "networkx", "numpy", "matplotlib", "pip"]
    
    for pkg_name in packages:
        try:
            version = importlib.metadata.version(pkg_name)
            
            # Versuchen, den Modulpfad zu finden
            path = "Pfad konnte nicht ermittelt werden"
            try:
                # __import__ lädt das Modul
                pkg_module = __import__(pkg_name) 
                
                if hasattr(pkg_module, '__file__'):
                    # Für einzelne Dateien (z.B. .../mesa/__init__.py)
                    path = pkg_module.__file__
                elif hasattr(pkg_module, '__path__'):
                    # Für Pakete (Verzeichnisse)
                    path = str(pkg_module.__path__)
            except ImportError:
                 path = "Modul konnte nicht importiert werden, obwohl Version gefunden wurde."
            except Exception as pe:
                 path = f"Fehler beim Pfadabruf: {pe}"

            print(f"\n  > {pkg_name}:")
            print(f"    Version: {version}")
            print(f"    Pfad:    {path}")
            
        except importlib.metadata.PackageNotFoundError:
            print(f"\n  > {pkg_name}: --- PAKET NICHT GEFUNDEN ---")
        except Exception as pkg_e:
            print(f"\n  > {pkg_name}: Fehler beim Abrufen der Infos ({pkg_e})")
            
    print("="*82 + "\n")

if __name__ == "__main__":
    print("Starte Diagnose-Skript...")
    try:
        print("Versuche 'import mesa'...")
        import mesa
        print(f"  > 'import mesa' erfolgreich. Pfad: {mesa.__file__}")
        
        print("Versuche 'from mesa.schedulers import StagedActivation'...")
        from mesa.schedulers import StagedActivation
        print("  > 'from mesa.schedulers...' erfolgreich.")
        
        print("\nDIAGNOSE: Alle kritischen Importe waren ERFOLGREICH.")
        print("Ihre Umgebung scheint jetzt korrekt konfiguriert zu sein.")
        print("Bitte versuchen Sie erneut, das Haupt-Simulationsskript auszuführen.")

    except Exception as e:
        print("\nFEHLER BEIM IMPORT AUFGETRETEN. Führe Diagnose aus...")
        print_diagnostic_info(e)