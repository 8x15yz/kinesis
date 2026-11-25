"""Aurora Lab: procedural northern lights over a frozen lake.
Only NumPy and Pygame are required. No image assets.
"""
import math
import numpy as np

W, H = 480, 360                 # internal rendering resolution
SCALE, FPS = 2, 30
HORIZON = 218
CELL_X, CELL_Y = 5, 7           # ASCII grid spacing (internal pixels)
AURORA_GAIN = 1.0
SEED = 37


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def hash2(x, y):
    # Deterministic lattice values. Not random on each frame.
    q = np.sin(x*127.1 + y*311.7 + SEED*13.17)*43758.5453
    return q - np.floor(q)


def noise(x, y):
    """2D value noise: interpolate four deterministic corner values."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = smooth(x-ix), smooth(y-iy)
    a = hash2(ix, iy)*(1-fx) + hash2(ix+1, iy)*fx
    b = hash2(ix, iy+1)*(1-fx) + hash2(ix+1, iy+1)*fx
    return a*(1-fy) + b*fy


def fbm(x, y):
    return .57*noise(x,y) + .29*noise(x*2.03+17,y*2.03) + .14*noise(x*4.1,y*4.1+9)


def add_color(image, field, color):
    image += field[...,None]*np.asarray(color, dtype=np.float32)


class Scene:
    def __init__(self):
        self.x = np.linspace(0,1,W,dtype=np.float32)[None,:]
        self.y = np.linspace(0,1,HORIZON,dtype=np.float32)[:,None]
        self.rng = np.random.default_rng(SEED)
        self.star_x = self.rng.integers(0,W,180)
        self.star_y = self.rng.integers(0,HORIZON-12,180)
        self.star_b = self.rng.uniform(.15,.8,180)
        self.star_phase = self.rng.uniform(0,2*np.pi,180)
        self.ridge = (HORIZON-5 - 8*noise(self.x[0]*9,3) - 13*noise(self.x[0]*3,7)).astype(int)
        self.forest = np.zeros((HORIZON,W),dtype=bool)
        # Tree silhouettes: triangular tiers plus trunks.
        yy,xx = np.ogrid[:HORIZON,:W]
        for cx in self.rng.integers(0,W,95):
            ground = self.ridge[cx]+3
            height = int(self.rng.integers(7,20))
            top = ground-height
            for k in range(3):
                start = top+k*height*.19
                end = min(ground,start+height*.57)
                width = (yy-start)*(.28+k*.12)
                self.forest |= (yy>=start)&(yy<=end)&(np.abs(xx-cx)<=width)
            self.forest |= (yy>=top)&(yy<=ground)&(np.abs(xx-cx)<=.6)
        self.mountain = yy >= self.ridge[None,:]
        # Intersect a perspective camera ray with a flat lake plane.
        d = (np.arange(H-HORIZON,dtype=np.float32)[:,None]+5)/(H-HORIZON+5)
        self.d = d
        self.z = 1.0/d
        self.world_x = (self.x-.5)*self.z*4.2
        self.grid_x, self.grid_y = np.meshgrid(np.arange(CELL_X//2,W,CELL_X),np.arange(CELL_Y//2,H,CELL_Y))
        self.glyph_seed = hash2(self.grid_x, self.grid_y)

    def sky(self,t):
        x,y = self.x,self.y
        sky = np.empty((HORIZON,W,3),dtype=np.float32)
        sky[:] = np.array([5,10,27]) + y[...,None]*np.array([9,17,26])
        # Sparse stars with continuous twinkle.
        s = self.star_b*(.85+.15*np.sin(t*1.6+self.star_phase))
        np.add.at(sky,(self.star_y,self.star_x),s[:,None]*np.array([175,199,230]))
        for phase,base,amp,strength in [(0.2,.39,.15,1.0),(2.8,.65,.13,.78),(5.0,.87,.055,.38)]:
            # The bottom edge of each curtain is a moving sum of waves.
            edge = base + amp*np.sin(2*np.pi*x*1.13 + phase + t*.21)
            edge += .060*np.sin(2*np.pi*x*2.6-phase-t*.32)
            edge += .027*np.sin(2*np.pi*x*5.0+phase+t*.18)
            delta = edge-y
            above = np.maximum(delta,0)
            # Vertical rays, changing smoothly over time.
            rays = .32+.68*np.power(noise(x*125+phase,t*.37),2)
            folds = .44+.56*smooth(noise(x*10+phase,t*.18)*1.4)
            rays *= folds
            height = .10+.27*noise(x*8+phase,t*.22+4)
            curtain = np.exp(-above/height)*smooth((delta+.012)/.035)*rays
            rim = np.exp(-(delta/.014)**2)*(.45+.55*folds)
            glow = np.exp(-(delta/.082)**2)*folds
            violet = curtain*smooth((above-.075)/.21)*(.3+.7*noise(x*6+phase,t*.2))
            green = curtain*(1-.65*smooth(above/.32))
            # Light contributions add in RGB space.
            k = strength*AURORA_GAIN
            add_color(sky,green*k,[8,183,153])
            add_color(sky,rim*k,[36,148,134])
            add_color(sky,glow*k,[6,49,68])
            add_color(sky,violet*k,[105,28,121])
        return np.clip(sky,0,255)

    def render(self,t,walk=0.0):
        sky = self.sky(t)
        img = np.empty((H,W,3),dtype=np.float32)
        img[:HORIZON] = sky
        # Sample the sky upside down; distort the reflection with ripples.
        d,z,x = self.d,self.z,self.world_x
        zw = z + walk
        ripple = np.sin(x*12+zw*3+t*.8)*(.7+4*d)
        ix = np.clip(np.rint(np.arange(W)[None,:]+ripple).astype(int),0,W-1)
        iy = np.broadcast_to(np.clip((HORIZON-1-d**.66*(HORIZON-2)).astype(int),0,HORIZON-1),ix.shape)
        reflected = sky[iy,ix]
        ice = np.broadcast_to(np.array([7,18,31],dtype=np.float32),reflected.shape).copy()
        ice += reflected*(.54-.22*d)[...,None]
        # Snow patches from multi-scale value noise on the ground plane.
        snow = smooth((fbm(x*1.7,zw*2.8)-.48)/.18)
        grain = noise(x*25,zw*35)
        snow_light = np.array([43,67,86])+grain[...,None]*np.array([29,35,40])
        ice = ice*(1-.73*snow[...,None]) + snow_light*snow[...,None]*.73
        # Narrow contour lines of noise produce irregular cracks.
        n1 = noise(x*1.05,zw*.68)
        n2 = noise(x*3.8+9,zw*1.8)
        c1 = np.exp(-((n1-.5)/.018)**2)
        c2 = np.exp(-((n2-.5)/.014)**2)*.48
        crack = np.maximum(c1,c2)*(1-snow)*smooth(d*4)
        add_color(ice,crack,[25,49,63])
        img[HORIZON:] = ice
        img[:HORIZON][self.mountain] = [10,21,34]
        img[:HORIZON][self.forest] = [3,10,18]
        return np.uint8(np.clip(img,0,255))

    def glyphs(self,img):
        """Yield grid coordinates, material-dependent characters and RGB."""
        colors = img[self.grid_y,self.grid_x].astype(np.float32)
        lum = colors @ np.array([.2126,.7152,.0722])
        chars_sky = np.array(list(' .:|1+*#'))
        chars_ice = np.array(list(' .:-~+=#'))
        level = np.clip((lum/31).astype(int)+1,0,7)
        sky = self.grid_y<HORIZON
        chars = np.where(sky,chars_sky[level],chars_ice[level])
        chars = np.where(sky&(lum>50)&(self.glyph_seed>.67),'|',chars)
        valid = ((lum>=13)|(self.glyph_seed>=.77))&(self.glyph_seed>=.15)&(chars!=' ')
        # Brighten characters so the ASCII layer remains visible on luminous areas.
        rgb = (np.clip(colors*.64 + 63,0,255).astype(int)//24*24)
        xs,ys = self.grid_x[valid].tolist(),self.grid_y[valid].tolist()
        cs,rgbs = chars[valid].tolist(),rgb[valid].tolist()
        return ((x,y,ch,tuple(col)) for x,y,ch,col in zip(xs,ys,cs,rgbs))



def main():
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W*SCALE,H*SCALE))
    pygame.display.set_caption('Aurora Lab | procedural ASCII landscape')
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('consolas,monospace', 12)
    hud_font = pygame.font.SysFont('consolas,monospace', 14)
    scene = Scene()
    cache = {}
    t=walk=0.0
    ascii_on,paused,hud_on=True,False,True
    running=True
    while running:
        dt=min(clock.tick(FPS)/1000,.05)
        for event in pygame.event.get():
            if event.type==pygame.QUIT: running=False
            elif event.type==pygame.KEYDOWN:
                if event.key==pygame.K_ESCAPE: running=False
                elif event.key==pygame.K_SPACE: paused=not paused
                elif event.key==pygame.K_a: ascii_on=not ascii_on
                elif event.key==pygame.K_h: hud_on=not hud_on
                elif event.key==pygame.K_s:
                    pygame.image.save(screen,'aurora_capture.png')
        if not running: break
        if not paused:
            t+=dt
            keys=pygame.key.get_pressed()
            walk+=dt*(.25+1.5*(int(keys[pygame.K_UP])-int(keys[pygame.K_DOWN])))
        rgb=scene.render(t,walk)
        surface=pygame.surfarray.make_surface(rgb.swapaxes(0,1))
        pygame.transform.smoothscale(surface,screen.get_size(),screen)
        count=0
        if ascii_on:
            for x,y,ch,color in scene.glyphs(rgb):
                key=(ch,color)
                if key not in cache:
                    glyph=font.render(ch,True,color)
                    glyph.set_alpha(165)
                    cache[key]=glyph
                screen.blit(cache[key],(x*SCALE-3,y*SCALE-5))
                count+=1
        if hud_on:
            lines=[f'AURORA LAB  |  {clock.get_fps():4.1f} fps  |  glyphs {count:,}',
                   f'time {t:6.1f} s  |  travel {walk:6.1f}  |  {"paused" if paused else "running"}',
                   'A ASCII   SPACE pause   UP/DOWN move   H HUD   S save   ESC quit']
            panel=pygame.Surface((W*SCALE,64),pygame.SRCALPHA)
            panel.fill((3,9,18,175))
            screen.blit(panel,(0,H*SCALE-64))
            for i,line in enumerate(lines):
                screen.blit(hud_font.render(line,True,(164,200,211)),(12,H*SCALE-60+i*18))
        pygame.display.flip()
    pygame.quit()


if __name__=='__main__':
    main()
