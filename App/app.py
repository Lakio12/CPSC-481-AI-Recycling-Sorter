# Imports
# =================================================
import tkinter as tk
from App.interface import create_interface
from App import styles


def main():
    # Application Initialization
    # =================================================
    root = tk.Tk()

    # Window Configuration
    # =================================================
    root.title("ML Recycling Sorter")
    root.geometry(styles.WINDOW_SIZE)
    root.minsize(
        styles.MIN_WINDOW_WIDTH,
        styles.MIN_WINDOW_HEIGHT
    )
    root.configure(bg=styles.BACKGROUND)

    # Optional Window Centering
    # =================================================
    # This is just to make the app initiate in direct center of screen
    width, height = map(int, styles.WINDOW_SIZE.split("x"))

    # Get monitor dimensions
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()

    # Calculate the center position
    x = (screen_width - width) // 2
    y = (screen_height - height) // 2

    # Apply window dimensions and position
    root.geometry(f"{width}x{height}+{x}+{y}")

    # Interface Initialization
    # =================================================
    create_interface(root)

    # Application Execution
    # =================================================
    root.mainloop()


# Entry Point
# =================================================
if __name__ == "__main__":
    main()
