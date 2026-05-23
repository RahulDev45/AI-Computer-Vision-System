import os

while True:

    print("\n========== AI COMPUTER VISION SYSTEM ==========\n")

    print("1. Face Anomyzer")
    print("2. Sign Language Detection")
    print("3. Color Detection")
    print("4. Exit")

    choice = input("\nEnter your choice: ")

    # =================================================
    # FACE ANOMYZER
    # =================================================

    if choice == '1':

        os.system(
            'python "Face Anomyzer/main.py"'
        )


    # =================================================
    # SIGN LANGUAGE DETECTION
    # =================================================

    elif choice == '2':

        os.system(
            'python "Sign Language Detection/test_model.py"'
        )

    # =================================================
    # COLOR DETECTION
    # =================================================

    elif choice == '3':

        os.system(
            'python "Color Detection/main.py"'
        )

    # =================================================
    # EXIT
    # =================================================

    elif choice == '4':

        print("\nExiting AI COMPUTER VISION SYSTEM...")
        break

    # =================================================
    # INVALID INPUT
    # =================================================

    else:

        print("\nInvalid Choice! Please enter valid option.")