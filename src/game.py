if __name__ == '__main__':
    #the entire game is wrapped in the main check
    #the ai uses multiprocessing to evaluate its legal moves in parallel
    #it will try to import this file (run a whole new game) into each process it spawns as they dont share memory
    #thats up to 7 library imports, game screens, game loops running simulatenously for no reason as well (no bueno)


    from ai import BOTS
    from board import Board
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import freeze_support
    freeze_support()

    import pygame, sys, time
    import settings
    import utility

    #globals
    pygame.init()
    pygame.display.set_caption("Connect 4")
    clock = pygame.time.Clock()
    screen = pygame.display.set_mode((settings.SCREEN_DIMS))
    game_active = False
    fps_ticks = 0
    curr_fps = 0
    active_pos = {
        1: (settings.SCREEN_DIMS[0]//4, screen.get_rect().top + settings.HEIGHT_DIV // 2),
        2: (3 * settings.SCREEN_DIMS[0]//4, screen.get_rect().top + settings.HEIGHT_DIV // 2)
    }
    columns = []
    hole_colors = []
    PLAYER = settings.PLAYER
    BOT = settings.BOT

    #the top section of the ui with the palyer and bot icons
    players_rect = pygame.Rect(screen.get_rect().left, screen.get_rect().top, screen.get_rect().width, 1 * settings.HEIGHT_DIV)
    bot = utility.circle_crop_image(pygame.image.load(utility.resource_path("assets/robot.png")).convert_alpha())
    person = utility.circle_crop_image(pygame.image.load(utility.resource_path("assets/you.png")).convert_alpha())

    gb = Board()
    working_depth = None #this controls how far into the future the ai looks
    mode = "user" #"user" = You vs Bot, "bots" = Bot vs Bot
    bot_types = {0: "Aggressive", 1: "Defensive"} #which bot plays each side: 0 = green (left), 1 = red (right)
    controllers = {0: None, 1: None} #None = human, otherwise the ai for that side
    last_move_time = 0 #when the last bot move was placed, used for the delay between bot moves
    menu_options = [] #extra menu buttons as (rect, kind, value, label), kind is "mode" or a side (0/1)

    #this part is to run get the ai's moves asynchronously without blocking the game loop
    executor = ThreadPoolExecutor(max_workers=2)
    future = None

    def draw_button(msg, left=None, right=None, x_center=None, color=None, text_color=None, font_size=48, outline=False):
        #function to draw a button with a message and specify its position
        color = color or settings.BTN_COLOR #defaults to the green button colour
        text_color = text_color or settings.TEXT_COLOR
        font = pygame.font.SysFont(None, font_size)
        msg_image = font.render(msg, True, text_color, color)
        msg_rect = msg_image.get_rect()

        width, height = msg_rect.width + settings.BTN_PADDING[0], msg_rect.height + settings.BTN_PADDING[1]
        rect = pygame.Rect(0,0,width, height)
        rect.centery = screen.get_rect().bottom - settings.HEIGHT_DIV // 2
        if left is not None:
            rect.left = left
        elif right is not None:
            rect.right = right
        elif x_center is not None:
            rect.centerx = x_center
        else:
            rect.centerx = screen.get_rect().centerx

        msg_rect.center = rect.center
        screen.fill(color, rect)
        screen.blit(msg_image, msg_rect)
        if outline: #white border so the button stands out
            pygame.draw.rect(screen, (255, 255, 255), rect, width=4, border_radius=8)
        return rect

    #these change at various points in the game loop so theyre kept global
    play_button = draw_button("")
    rematch_button = draw_button("")
    new_bot_button = draw_button("")
    quit_button = pygame.Rect(0, 0, 0, 0) #redrawn every frame at the bottom right
    speed_button = pygame.Rect(0, 0, 0, 0) #redrawn every frame at the bottom left during bot vs bot
    fast_mode = False #when on, bot vs bot skips the pause between moves
    QUIT_COLOR = (150, 60, 60) #muted red so quit doesnt look like a go button
    SPEED_COLOR = (67, 146, 186) #blue
    SELECTED_COLOR = (245, 208, 73) #gold, so green is only used for buttons that do something
    bot_choices = []

    def quit_game():
        #closes the window straight away; an unfinished bot search just runs out in the background
        executor.shutdown(wait=False, cancel_futures=True)
        pygame.quit()
        sys.exit()

    def check_buttons(mouse_x, mouse_y):
        #game_active = the player is playing a specific bot depth and can rematch is he loses
        #gb.game_over = the player is currently playing a game
        global working_depth, mode, last_move_time, fast_mode
        global game_active, gb, hole_colors
        if quit_button.collidepoint(mouse_x, mouse_y):
            quit_game()
        if game_active and mode == "bots" and speed_button.collidepoint(mouse_x, mouse_y):
            fast_mode = not fast_mode #toggles the pause between bot moves
            return
        if not game_active and working_depth is not None and play_button.collidepoint(mouse_x, mouse_y):
            game_active = True
            #build the controllers: in You vs Bot the green side is the human (None)
            controllers[0] = None if mode == "user" else make_bot(bot_types[0])
            controllers[1] = make_bot(bot_types[1])
            #reset the board
            gb = Board()
            hole_colors = []
            last_move_time = time.time()
            draw_screen()
        elif game_active and gb.game_over and rematch_button.collidepoint(mouse_x, mouse_y):
            # reset the board
            gb = Board()
            hole_colors = []
            last_move_time = time.time()
            draw_screen()
        elif game_active and gb.game_over and new_bot_button.collidepoint(mouse_x, mouse_y):
            #resets the game state when so you can go back to the main menu and switch bots
            working_depth = None
            game_active = False
        elif not game_active:
            #this is for selecting bot difficulty
            for rect, depth in bot_choices:
                if rect.collidepoint(mouse_x, mouse_y):
                    working_depth = depth
            #this is for the mode and bot type buttons
            for rect, kind, value, label in menu_options:
                if rect.collidepoint(mouse_x, mouse_y):
                    if kind == "mode":
                        mode = value
                    elif kind == 1 or mode == "bots": #the green bot's buttons are hidden in You vs Bot
                        bot_types[kind] = value

    def make_bot(name):
        #builds the ai for one side using the depth chosen in the menu
        bot_ai = BOTS[name](gb)
        bot_ai.depth = working_depth
        return bot_ai

    def side_label(side):
        #short name shown next to each side's icon
        if controllers[side] is None:
            return "You"
        name = bot_types[side]
        return name if name == "Random" else f"{name} d{working_depth}"

    def status_text():
        #the message in the middle of the top bar
        if mode == "user":
            return gb.msg #the board's own "Your turn" / "You win" messages
        names = {0: "Green", 1: "Red"}
        if gb.game_over:
            return "Draw" if gb.winner is None else f"{names[gb.winner]} wins"
        return f"{names[gb.turn]} to move"


    def draw_message(msg,
                     bg_col=settings.PLAYER_RECT_COLOR,
                     txt_col=settings.TEXT_COLOR,
                     center=(screen.get_rect().centerx, screen.get_rect().top + settings.HEIGHT_DIV // 2)):

        #function to draw a message on the screen
        font = pygame.font.SysFont(None, 48)
        msg_image = font.render(msg, True, txt_col, bg_col)
        msg_rect = msg_image.get_rect()
        msg_rect.center = center
        screen.blit(msg_image, msg_rect)

    def draw_fps():
        #function to draw the fps the game is running at
        global fps_ticks, curr_fps
        fps_ticks += 1
        if fps_ticks > settings.FPS_TICK_LIMIT:
            curr_fps = int(clock.get_fps())
            fps_ticks = 0

        font = pygame.font.SysFont(None, 30)
        fps_surface = font.render(f"FPS: {curr_fps}", True, (0, 0, 0))
        fps_bg = pygame.Rect(10, 10, 100, 30)
        screen.fill((settings.PLAYER_RECT_COLOR), fps_bg)
        screen.blit(fps_surface, (10, 10))

    def place_at(col):
        #updates board state and board ui
        hole = gb.advance_turn(col)
        if hole:
            hole_colors[hole[0]][hole[1]] = settings.PLAYER_COLORS[gb.turn + 1]

    def create_bot_choices():
        #runs on startup to make the selectable rectangles for choosing the bot difficulty and load them into a list
        global bot_choices
        container_left = screen.get_rect().centerx - settings.SCREEN_DIMS[0] // 5 #choice rects are contained in
        width = settings.SCREEN_DIMS[0] // 10
        for i in range(4):
            rect = pygame.Rect(container_left + i * width, 0, width, settings.HEIGHT_DIV)
            rect.centery = settings.HEIGHT_DIV // 2
            bot_choices.append((rect, i*2))

    def draw_bot_select():
        #draws the bot images and rectangles every frame
        hdiv = settings.HEIGHT_DIV
        padding = settings.PADDING
        mouse_pos = pygame.mouse.get_pos()
        i = 0
        for rect, depth in bot_choices:
            if rect.collidepoint(mouse_pos):
                color = settings.PLAYER_RECT_COLOR_SELECTED #changes color if the mouse if hovering over it
            else:
                color = settings.PLAYER_RECT_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=settings.PADDING)
            bot_img = pygame.transform.scale(bot, (hdiv - 2 * padding, hdiv - 2 * padding))
            pygame.draw.circle(screen, settings.BOT_LEVEL_COLORS[i], rect.center, hdiv // 2 - padding)
            screen.blit(bot_img, bot_img.get_rect(center=rect.center))
            if depth == working_depth: #white border marks the chosen difficulty
                pygame.draw.rect(screen, (255, 255, 255), rect, width=4, border_radius=settings.PADDING)
            i += 1

    def create_menu_options():
        #runs on startup to make the mode buttons and the bot type buttons (one row per bot)
        mid = screen.get_rect().centerx
        w, h, gap = 200, 56, 20
        for i, (value, label) in enumerate((("user", "You vs Bot"), ("bots", "Bot vs Bot"))):
            rect = pygame.Rect(0, 230, w + 40, h)
            rect.centerx = mid + (i * 2 - 1) * ((w + 40) // 2 + gap // 2)
            menu_options.append((rect, "mode", value, label))
        for side, y in ((1, 370), (0, 510)): #red bot row, then green bot row
            for i, name in enumerate(BOTS):
                rect = pygame.Rect(0, y, w, h)
                rect.centerx = mid + int((i - (len(BOTS) - 1) / 2) * (w + gap))
                menu_options.append((rect, side, name, name))

    def draw_menu_options():
        #draws the mode and bot type buttons every frame
        font = pygame.font.SysFont(None, 36)
        mid = screen.get_rect().centerx
        mouse_pos = pygame.mouse.get_pos()
        bots_mode = mode == "bots"
        draw_message("Bot 2 (red)" if bots_mode else "Opponent (red)", bg_col=settings.BG_COLOR,
                     txt_col=settings.PLAYER_COLORS[1], center=(mid, 335))
        if bots_mode: #the green bot only exists in Bot vs Bot
            draw_message("Bot 1 (green)", bg_col=settings.BG_COLOR,
                         txt_col=settings.PLAYER_COLORS[2], center=(mid, 475))
        for rect, kind, value, label in menu_options:
            if kind == 0 and not bots_mode:
                continue
            chosen = (mode == value) if kind == "mode" else (bot_types[kind] == value)
            text_color = settings.TEXT_COLOR
            if chosen:
                color, text_color = SELECTED_COLOR, (30, 30, 30) #gold with dark text
            elif rect.collidepoint(mouse_pos):
                color = settings.PLAYER_RECT_COLOR_SELECTED #changes color if the mouse if hovering over it
            else:
                color = settings.PLAYER_RECT_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=settings.PADDING)
            text = font.render(label, True, text_color)
            screen.blit(text, text.get_rect(center=rect.center))

    def check_events():
        #checks for user input every frame
        for event in pygame.event.get():
            mouse_pos = pygame.mouse.get_pos()
            if event.type == pygame.QUIT:
                quit_game()
            if event.type == pygame.MOUSEBUTTONDOWN:
                check_buttons(*mouse_pos)
                #only accept board clicks on the player's turn while the game is still running
                if game_active and controllers[gb.turn] is None and not gb.game_over:
                    for i, rect in enumerate(columns):
                        if rect.collidepoint(mouse_pos):
                            place_at(i)
                            break            #one click can only hit one column

    def draw_screen():
        #draws the screen when the game isnt currently active  and creates and stores the hole coordinates
        global columns, players_rect
        columns = []
        hdiv = settings.HEIGHT_DIV
        b_width = settings.BOARD_WIDTH
        b_height = settings.BOARD_HEIGHT
        bg_col = settings.BG_COLOR
        padding = settings.PADDING

        #screen sections
        screen.fill((settings.PLAYER_RECT_COLOR), players_rect)
        bg = pygame.Rect(screen.get_rect().left, players_rect.bottom, screen.get_rect().width, screen.get_height() - players_rect.height)
        screen.fill(bg_col, bg)

        #draws board
        board_left = int(screen.get_rect().centerx - hdiv * b_width / 2)
        board_top = bg.top + hdiv
        board_rect = pygame.Rect(board_left, board_top, b_width*hdiv, b_height*hdiv)
        board = pygame.Rect(board_left - padding, board_top - padding, board_rect.width + 2 * padding , board_rect.height + 2 * padding)
        pygame.draw.rect(screen, (67, 146, 186), board, border_radius=padding)

        #stores hole positions
        for row in range(b_height):
            hole_colors.append([])

        left = board_rect.left
        for i in range(b_width):
            top = board_rect.top
            for j in range(b_height):
                hole = pygame.draw.circle(screen, bg_col, (left+hdiv//2, top+hdiv//2), hdiv//2-padding/2)
                top += hdiv
                hole_colors[j].append(bg_col)
            column = pygame.Rect(left, board_rect.top, hdiv, board_rect.height)
            columns.append(column)
            left += hdiv

    def update_screen():
        global bot, person
        hdiv = settings.HEIGHT_DIV
        b_height = settings.BOARD_HEIGHT
        screen_quarter = settings.SCREEN_DIMS[0]//4
        padding = settings.PADDING
        mouse_pos = pygame.mouse.get_pos()

        #draws the top bar with the player and bot icons
        screen.fill((settings.PLAYER_RECT_COLOR), players_rect)
        pygame.draw.circle(screen, (255,255,255), active_pos[gb.turn+1],hdiv // 2 - padding/2)

        bot = pygame.transform.scale(bot, (hdiv - 2*padding, hdiv - 2*padding))
        person = pygame.transform.scale(person, (hdiv - 2*padding, hdiv - 2*padding))
        player_circle = pygame.draw.circle(screen, settings.PLAYER_COLORS[2], (screen_quarter, screen.get_rect().top + hdiv // 2),
                                           hdiv // 2 - padding)
        ai_circle = pygame.draw.circle(screen, settings.PLAYER_COLORS[1], (screen_quarter * 3, screen.get_rect().top + hdiv // 2),
                                       hdiv // 2 - padding)
        #humans get the person icon, bots get the robot icon
        left_img = person if controllers[0] is None else bot
        right_img = person if controllers[1] is None else bot
        screen.blit(right_img, right_img.get_rect(center=(screen_quarter * 3, screen.get_rect().top + hdiv//2)))
        screen.blit(left_img, left_img.get_rect(center=(screen_quarter, screen.get_rect().top + hdiv//2)))

        #names of the two players, drawn beside their icons
        label_font = pygame.font.SysFont(None, 32)
        label_gap = hdiv // 2 + 8
        left_label = label_font.render(side_label(0), True, settings.TEXT_COLOR)
        right_label = label_font.render(side_label(1), True, settings.TEXT_COLOR)
        screen.blit(left_label, left_label.get_rect(midright=(screen_quarter - label_gap, screen.get_rect().top + hdiv//2)))
        screen.blit(right_label, right_label.get_rect(midleft=(screen_quarter * 3 + label_gap, screen.get_rect().top + hdiv//2)))

        #draws the columns, their holes and their pieces every frame
        for i, rect in enumerate(columns):
            if rect.collidepoint(mouse_pos): #highlights the mouse if its being selected
                color = settings.PLAYER_RECT_COLOR_SELECTED
            else:
                color = settings.PLAYER_RECT_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=padding)
            top = rect.top
            for j in range(b_height):
                hole_color = hole_colors[b_height - 1 - j][i]
                pygame.draw.circle(screen, hole_color, (rect.left + hdiv // 2, top + hdiv // 2), hdiv // 2 - padding / 2)
                top += hdiv

        draw_fps()

    #game startup
    draw_screen()
    pygame.display.flip()
    create_bot_choices()
    create_menu_options()
    start, end = 0, 0 #start and end points to measure how long it takes the bot to calculate a move (for debug)

    while True:
        #game loop that does things every frame
        check_events()
        if game_active:
            if gb.game_over:
                #when you lose it shows buttons to rematch or play a new bot
                update_screen()
                rematch_button = draw_button("Rematch", right=screen.get_rect().centerx - settings.BTN_PADDING[0])
                new_bot_button = draw_button("New Bot", left=screen.get_rect().centerx + settings.BTN_PADDING[0])
            else:
                #gets the bot's move on its turn
                update_screen()
                bot_ai = controllers[gb.turn] #None when it is a human's turn
                if bot_ai is not None:
                    #creates a separate thread to get the bot to calculate a move asynchronously
                    if future is None: #checks if there is currently a thread waiting for a move from the ai
                        if time.time() - last_move_time >= (0 if fast_mode else settings.BOT_MOVE_DELAY): #short pause so bot vs bot is watchable
                            bot_ai.gb = gb
                            start = time.time() #measures how long it takes the bot to calculate a move (for debug)
                            # sends the get_move function to be executed and await a result
                            future = executor.submit(bot_ai.get_move, gb.turn)
                    elif future.done(): #when a result is received
                        move = future.result()
                        end = time.time()
                        print(f"ai chose {move} in {round(end - start, 6)} seconds")
                        if move is not None:
                            place_at(move)
                        future = None #resets the thread
                        last_move_time = time.time()
            draw_message(status_text()) #shows whose turn it is, or the result
        else: #returning to main menu
            #plain menu background instead of the empty board, so the new buttons are readable
            screen.fill(settings.PLAYER_RECT_COLOR, players_rect)
            screen.fill(settings.BG_COLOR, pygame.Rect(0, players_rect.bottom, settings.SCREEN_DIMS[0], settings.SCREEN_DIMS[1] - players_rect.height))
            draw_bot_select()
            draw_menu_options()
            draw_message("Choose bot difficulty" + (" (both bots)" if mode == "bots" else ""),
                         bg_col=settings.BG_COLOR,
                         center=(screen.get_rect().centerx, screen.get_rect().top + 3 * settings.HEIGHT_DIV // 2))
            mid_x = screen.get_rect().centerx
            if working_depth is not None: #the big green start button is only live once a difficulty is chosen
                hovering = play_button.collidepoint(pygame.mouse.get_pos())
                play_button = draw_button("Start Game", font_size=64, outline=True,
                                          color=(70, 205, 120) if hovering else settings.BTN_COLOR)
            else: #greyed out with a hint until then
                draw_button("Start Game", font_size=64, color=(70, 68, 80), text_color=(140, 140, 150))
                draw_message("Choose a difficulty above to start", bg_col=settings.BG_COLOR,
                             txt_col=(245, 208, 73), center=(mid_x, 680))
        #quit is always available, speed only while two bots are playing each other
        quit_button = draw_button("Quit", right=screen.get_rect().right - 20, color=QUIT_COLOR, font_size=36)
        if game_active and mode == "bots":
            screen.fill(settings.BG_COLOR, pygame.Rect(0, 720, 300, 80)) #clears the old label before redrawing
            speed_button = draw_button("Speed: Fast" if fast_mode else "Speed: Normal", left=20,
                                       color=SPEED_COLOR, font_size=36)
        pygame.display.flip() #redraws the screen every frame
        clock.tick(settings.FPS) #caps FPS
