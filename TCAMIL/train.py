"""TCAMIL train entry point."""
from TCAMIL.utils.experiment import main as run_experiment

def main(argv=None):
    return run_experiment('train', argv)

if __name__ == "__main__":
    main()
