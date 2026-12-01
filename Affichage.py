import numpy as np
import cv2
import math


#constantes
NOMBRE_CASES_X = 4
NOMBRE_CASES_Y = 4
COLOR_GREEN = (0, 255, 0)
COLOR_GRAY = (30, 30, 30)
COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_ROSE = (255, 0, 127)
TRANSPARENCY = 0.65
DOT_RADIUS = 8
LINE_THICKNESS = 2
ARROW_LENGTH = 80
CONVERSION_TO_M = 1000
SCALE_FACTOR = 2.448



def draw_path_on_image(image, path, thymio_pos, orientation, filter_matrix, map):
    # image.shape is (height, width, channels) -> (y, x)
    height, width = image.shape[:2]
    taille_case = 150
    overlay = image.copy()
    orientation = -math.radians(orientation)  # Convert orientation to radians
    scalingx = width /(NOMBRE_CASES_X*taille_case) 
    scalingy = height /(NOMBRE_CASES_Y*taille_case)
    thymio_pos = (int(thymio_pos[0] * scalingx*CONVERSION_TO_M), int(thymio_pos[1] * scalingy*CONVERSION_TO_M))  # Ensure thymio_pos is in integer pixel coordinates

    # Convert all path points to integer pixel coordinates first
    pixel_path = []
    for point in path:
        px = int((point[0] * scalingx))
        py = int((point[1] * scalingy))
        pixel_path.append((px, py))


    #Draw obstacles and arrival point -------------------------------------------------------------------

    for y in range(len(map)):
        for x in range(len(map[0])):
            if map[y][x] == 0: 
                top_left = (int(x*width/NOMBRE_CASES_X), int(y * height/NOMBRE_CASES_Y))
                bottom_right = (int((x + 1) * width/NOMBRE_CASES_X), int((y + 1) * height/NOMBRE_CASES_Y))
                cv2.rectangle(image, top_left, bottom_right, COLOR_GRAY, -1)

    top_left_arrive = (int((path[-1][0]*scalingx)-width/8+15), int((path[-1][1]* scalingy)-height/8+10))
    bottom_right_arrive = (int((path[-1][0]* scalingx + width/8)-10), int((path[-1][1] * scalingy + height/8))-15)
    cv2.rectangle(image, top_left_arrive, bottom_right_arrive, COLOR_GREEN, -1)




    #Draw Path and Dots -----------------------------------------------------------------------------------

    # Draw circles at each point and lines between consecutive points
    for i in range(len(pixel_path)):
        cv2.circle(image, pixel_path[i], DOT_RADIUS, COLOR_RED, -1)
        if i < len(pixel_path) - 1:
            cv2.line(image, pixel_path[i], pixel_path[i + 1], COLOR_RED, LINE_THICKNESS)

    # Connect Thymio's position to the first scaled point of the path
    if pixel_path:
        cv2.line(image, thymio_pos, pixel_path[0], COLOR_GREEN, LINE_THICKNESS)


    #Draw Thymio's position, orientation and uncertainty shapes -------------------------------------------------------------------
    # Cast arrow endpoint coordinates to int
    arrow_end = (
        int(thymio_pos[0] + ARROW_LENGTH * math.cos(orientation)),
        int(thymio_pos[1] + ARROW_LENGTH * math.sin(orientation))
    )
    cv2.arrowedLine(image, thymio_pos, arrow_end, COLOR_BLUE, LINE_THICKNESS, tipLength=0.25)
    cv2.circle(image, thymio_pos, DOT_RADIUS, COLOR_GREEN, -1)

    # Ellipse de Position -----------------------------------------------------------------------
    # Ellipse de Position -----------------------------------------------------------------------
    # Scale covariance from m^2 to pixel^2
    S = np.diag([scalingx * CONVERSION_TO_M, scalingy * CONVERSION_TO_M])
    cov_px = S @ filter_matrix[0:2, 0:2] @ S.T

    eigvals, eigvecs = np.linalg.eigh(cov_px)

    a = SCALE_FACTOR * np.sqrt(max(eigvals[1], 0.0))
    b = SCALE_FACTOR * np.sqrt(max(eigvals[0], 0.0))

    v1 = eigvecs[:, 1]
    angle_deg = np.degrees(np.arctan2(v1[1], v1[0]))

    axes = (int(round(a)), int(round(b)))
    cv2.ellipse(image, thymio_pos, axes, angle_deg, 0, 360, COLOR_ORANGE, LINE_THICKNESS, lineType=cv2.LINE_AA)


   # Uncertainty triangle (orientation cone from filter_matrix[2, 2]) ---------------------------
    sigma_theta = math.sqrt(max(filter_matrix[2, 2], 0.0))
    delta_theta = 2.0 * sigma_theta  # 95% confidence half-angle in radians (use 1.0 * sigma_theta for 1-sigma)
    cone_length = ARROW_LENGTH       # Length of the triangle sides in pixels

    p1 = thymio_pos
    p2 = (
        int(round(thymio_pos[0] + cone_length * math.cos(orientation - delta_theta))),
        int(round(thymio_pos[1] + cone_length * math.sin(orientation - delta_theta)))
    )
    p3 = (
        int(round(thymio_pos[0] + cone_length * math.cos(orientation + delta_theta))),
        int(round(thymio_pos[1] + cone_length * math.sin(orientation + delta_theta)))
    )

    triangle = np.array([p1, p2, p3], np.int32)
    cv2.polylines(image, [triangle], isClosed=True, color=COLOR_ROSE, thickness=LINE_THICKNESS, lineType=cv2.LINE_AA)


    #Set transparency ---------------------------------------------------------------------------------------

    image_transparent = cv2.addWeighted(overlay, TRANSPARENCY, image, 1 - TRANSPARENCY, 0)


    
    #print(path[-1][0]*scalingx, path[-1][1] * scalingy)
    #print(path[-1][0]*scalingx, path[-1][1] * scalingy)
    


    return image_transparent
