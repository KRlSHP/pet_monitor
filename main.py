from pet_monitor.app import PetMonitor


def main():
    monitor = PetMonitor()
    try:
        monitor.run()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.shutdown()


if __name__ == "__main__":
    main()