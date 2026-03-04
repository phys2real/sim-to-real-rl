import cv2

# List of dictionaries in OpenCV
dictionaries = [
    cv2.aruco.DICT_4X4_50,
    cv2.aruco.DICT_4X4_100,
    cv2.aruco.DICT_4X4_250,
    cv2.aruco.DICT_4X4_1000,
    # cv2.aruco.DICT_5X5_50,
    # cv2.aruco.DICT_5X5_100,
    # cv2.aruco.DICT_6X6_50,
    # cv2.aruco.DICT_6X6_100,
    # cv2.aruco.DICT_7X7_50,
    # cv2.aruco.DICT_7X7_100
]

marker_id = 0
marker_size = 200  # Size of the marker in pixels

for dictionary_id in dictionaries:
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    marker_image = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_size)

    # Display or save the marker for comparison
    cv2.imshow(f"Dictionary {dictionary_id}", marker_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
